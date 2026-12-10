/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <mockcpp/mockcpp.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <ifaddrs.h>
#include <arpa/inet.h>
#include <net/if.h>
#include <string>
#include <vector>
#include <stdarg.h>
#include "npu_nic_affinity.h"
#include "rank_info_types.h"
#include "topo_addr_info.h"
#include "hal.h"
#include "securec.h"
#include "topo_addr_info_log.h"
#include "topo.h"
#include "xml_parser.h"

extern "C" void reinit_ibv_ops();

static void TestLogRecord(int moduleId, int level, const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    printf("[UT_TOPO] ");
    vprintf(fmt, args);
    printf("\n");
    va_end(args);
}

static int TestCheckLogLevel(int moduleId, int logLevel) { return 1; /* 允许所有级别 */ }

/* ──────── Wrap getifaddrs / freeifaddrs ──────── */

static struct ifaddrs* g_fakeIfaddr = NULL;
static bool g_fakeIfaddrsFail = false; /* true=模拟 getifaddrs 系统调用失败 */

extern "C" int __wrap_getifaddrs(struct ifaddrs** ifap)
{
    if (g_fakeIfaddrsFail) {
        *ifap = NULL;
        return -1;
    }
    *ifap = g_fakeIfaddr;
    return 0;
}

extern "C" void __wrap_freeifaddrs(struct ifaddrs* ifa) { /* 我们的假数据是静态管理的，不需要释放 */ }

/* 供同一测试二进制内的其他测试文件设置 getifaddrs 的返回值，或模拟 getifaddrs 调用失败 */
extern "C" void UtSetGetifaddrsResult(struct ifaddrs* head) { g_fakeIfaddr = head; }
extern "C" void UtSetGetifaddrsFail(bool fail) { g_fakeIfaddrsFail = fail; }

static bool g_sprintfFail = false;

/* 供同一测试二进制内的其他测试文件模拟 sprintf_s 失败 */
extern "C" void UtSetSprintfFail(bool fail) { g_sprintfFail = fail; }

/* 未开启失败开关时保持原桩行为：执行格式化并返回 1 */
extern "C" int __wrap_sprintf_s(char* strDest, size_t destMax, const char* format, ...)
{
    (void)destMax;
    if (g_sprintfFail) {
        return -1;
    }
    va_list args;
    va_start(args, format);
    (void)vsprintf(strDest, format, args);
    va_end(args);
    return 1;
}

/* 逐节点释放整条 ifaddrs 链：链由头插构建，不能只回收头节点；供同一测试二进制内的其他测试文件复用 */
extern "C" void UtFreeIfaddrsChain(struct ifaddrs* head)
{
    struct ifaddrs* ifa = head;
    while (ifa != NULL) {
        struct ifaddrs* next = ifa->ifa_next;
        free(ifa->ifa_name);
        free(ifa->ifa_addr);
        free(ifa);
        ifa = next;
    }
}

static void TeardownFakeNet()
{
    UtFreeIfaddrsChain(g_fakeIfaddr);
    g_fakeIfaddr = NULL;
}

/* 单条假网卡地址描述：name/addr 可为 NULL（模拟异常节点），addr 按是否含 ':' 判 IPv4/IPv6 */
struct FakeIfaddr {
    const char* name;
    unsigned int flags;
    const char* addr;
};

/* 按列表头插构建假 ifaddrs 链（链序与入参相反），head 经 outHead 返回，不写 g_fakeIfaddr */
static void BuildFakeIfaddrsChain(struct ifaddrs** outHead, const FakeIfaddr* list, int n)
{
    struct ifaddrs* head = NULL;
    for (int i = 0; i < n; i++) {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ASSERT_NE(ifa, nullptr);
        ifa->ifa_next = head;
        if (list[i].name != NULL) {
            ifa->ifa_name = strdup(list[i].name);
            ASSERT_NE(ifa->ifa_name, nullptr);
        }
        ifa->ifa_flags = list[i].flags;
        if (list[i].addr != NULL) {
            if (strchr(list[i].addr, ':') != NULL) {
                struct sockaddr_in6* sin6 = (struct sockaddr_in6*)calloc(1, sizeof(struct sockaddr_in6));
                ASSERT_NE(sin6, nullptr);
                sin6->sin6_family = AF_INET6;
                ASSERT_EQ(inet_pton(AF_INET6, list[i].addr, &sin6->sin6_addr), 1);
                ifa->ifa_addr = (struct sockaddr*)sin6;
            } else {
                struct sockaddr_in* sin = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
                ASSERT_NE(sin, nullptr);
                sin->sin_family = AF_INET;
                ASSERT_EQ(inet_pton(AF_INET, list[i].addr, &sin->sin_addr), 1);
                ifa->ifa_addr = (struct sockaddr*)sin;
            }
        }
        head = ifa;
    }
    *outHead = head;
}

/* ──────── 假 HCA GID 表 ────────
   生产代码以 /sys/class/infiniband/<hca>/ports/<port>/gids/<idx> 解析 HCA 地址，
   并要求 <port>/state 为 ACTIVE、gid_attrs/types/<idx> 为 RoCE v2。
   UT 将“HCA → eth → 假网卡 IP”映射写成等价 GID（IPv4 写成 v4-mapped 形式），
   使既有用例的 IP 期望保持不变；GID 解析/过滤类用例可用 WriteFakeGidAt 显式覆盖。 */
struct FakeHcaEntry {
    std::string hca;
    std::string eth;
};
static std::vector<FakeHcaEntry> g_fakeHcas;

/* 逐级创建目录（mkdir -p 语义） */
static void EnsureDir(const char* path)
{
    char tmp[512];
    strncpy_s(tmp, sizeof(tmp), path, sizeof(tmp) - 1);
    for (char* c = tmp + 1; *c != '\0'; c++) {
        if (*c == '/') {
            *c = '\0';
            mkdir(tmp, 0755);
            *c = '/';
        }
    }
    mkdir(tmp, 0755);
}

/* 写端口 state 文件（内容形如 "4: ACTIVE"），GID 扫描要求端口 ACTIVE */
static void WriteFakePortState(const char* hca, unsigned int port, const char* state)
{
    char dir[512];
    sprintf_s(dir, sizeof(dir), "/tmp/ut_hca/%s/ports/%u", hca, port);
    EnsureDir(dir);
    char path[576];
    sprintf_s(path, sizeof(path), "%s/state", dir);
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    fprintf(fp, "%s\n", state);
    fclose(fp);
}

/* 写 GID 类型文件（gid_attrs/types/<idx>），非 RoCE v2 的 GID 不参与择优 */
static void WriteFakeGidType(const char* hca, unsigned int port, unsigned int idx, const char* type)
{
    char dir[512];
    sprintf_s(dir, sizeof(dir), "/tmp/ut_hca/%s/ports/%u/gid_attrs/types", hca, port);
    EnsureDir(dir);
    char path[576];
    sprintf_s(path, sizeof(path), "%s/%u", dir, idx);
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    fprintf(fp, "%s\n", type);
    fclose(fp);
}

/* 显式写单个 GID：IPv4 文本转成 v4-mapped GID（::ffff:a.b.c.d），IPv6 原样写入 */
static void WriteFakeGidAt(const char* hca, unsigned int port, unsigned int idx, const char* ipStr)
{
    char dir[512];
    sprintf_s(dir, sizeof(dir), "/tmp/ut_hca/%s/ports/%u/gids", hca, port);
    EnsureDir(dir);
    char path[576];
    sprintf_s(path, sizeof(path), "%s/%u", dir, idx);
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    if (strchr(ipStr, ':') != NULL) {
        fputs(ipStr, fp);
    } else {
        fprintf(fp, "::ffff:%s", ipStr);
    }
    fputc('\n', fp);
    fclose(fp);
    /* 生产代码要求端口 ACTIVE 且类型为 RoCE v2，默认随 GID 一起生成，用例可覆盖 */
    WriteFakePortState(hca, port, "4: ACTIVE");
    WriteFakeGidType(hca, port, idx, "RoCE v2");
}

/* 为 HCA 补建老路径目录骨架：/tmp/ut_hca/<hca>/device/net/<eth>（GID 不可用时的回退路径） */
static void SetupFakeNetDev(const char* hca, const char* eth)
{
    char path[512];
    sprintf_s(path, sizeof(path), "/tmp/ut_hca/%s/device/net/%s", hca, eth);
    EnsureDir(path);
}

/* 建立 netdev→HCA 反向映射：/tmp/ut_sysfs/net/<eth>/device/infiniband/<hca> */
static void SetupFakeNetdevHca(const char* eth, const char* hca)
{
    char path[512];
    sprintf_s(path, sizeof(path), "/tmp/ut_sysfs/net/%s/device/infiniband/%s", eth, hca);
    EnsureDir(path);
}

/* 写 /tmp/ut_sysfs/net/<iface>/<attr>，内容补行尾换行（与真实 sysfs 一致） */
static void WriteFakeSysfsAttr(const char* iface, const char* attr, const char* value)
{
    char dir[512];
    sprintf_s(dir, sizeof(dir), "/tmp/ut_sysfs/net/%s", iface);
    EnsureDir(dir);
    char path[576];
    sprintf_s(path, sizeof(path), "%s/%s", dir, attr);
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    fprintf(fp, "%s\n", value);
    fclose(fp);
}

/* 清空 HCA 所有端口的 GID 文件，模拟“GID 表为空/无可用地址” */
static void ClearFakeGids(const char* hca)
{
    char portsPath[512];
    sprintf_s(portsPath, sizeof(portsPath), "/tmp/ut_hca/%s/ports", hca);
    DIR* portsDir = opendir(portsPath);
    if (portsDir == NULL) {
        return;
    }
    struct dirent* portEntry = NULL;
    while ((portEntry = readdir(portsDir)) != NULL) {
        if (portEntry->d_name[0] < '0' || portEntry->d_name[0] > '9') {
            continue;
        }
        char gidsPath[512];
        sprintf_s(gidsPath, sizeof(gidsPath), "%s/%s/gids", portsPath, portEntry->d_name);
        DIR* gidsDir = opendir(gidsPath);
        if (gidsDir == NULL) {
            continue;
        }
        struct dirent* gidEntry = NULL;
        while ((gidEntry = readdir(gidsDir)) != NULL) {
            if (gidEntry->d_name[0] < '0' || gidEntry->d_name[0] > '9') {
                continue;
            }
            char gidPath[576];
            sprintf_s(gidPath, sizeof(gidPath), "%s/%s", gidsPath, gidEntry->d_name);
            unlink(gidPath);
        }
        closedir(gidsDir);
    }
    closedir(portsDir);
}

/* 从假网卡链取 eth 的可用地址：IPv4 优先，无 IPv4 时取首个非链路本地 IPv6 */
static bool FindFakeIpByEth(const char* eth, char* out, size_t outSize)
{
    bool hasIpv6 = false;
    char ipv6[64] = {0};
    for (struct ifaddrs* ifa = g_fakeIfaddr; ifa != NULL; ifa = ifa->ifa_next) {
        if (ifa->ifa_addr == NULL || ifa->ifa_name == NULL || strcmp(ifa->ifa_name, eth) != 0) {
            continue;
        }
        if ((ifa->ifa_flags & (IFF_UP | IFF_RUNNING)) != (IFF_UP | IFF_RUNNING)) {
            continue;
        }
        if (ifa->ifa_addr->sa_family == AF_INET) {
            struct sockaddr_in* sin = (struct sockaddr_in*)ifa->ifa_addr;
            if (inet_ntop(AF_INET, &sin->sin_addr, out, (socklen_t)outSize) != NULL) {
                return true;
            }
            continue;
        }
        if (ifa->ifa_addr->sa_family == AF_INET6 && !hasIpv6) {
            struct sockaddr_in6* sin6 = (struct sockaddr_in6*)ifa->ifa_addr;
            /* 链路本地 fe80::/64 不可用，与生产代码 EthToIp 一致 */
            if (sin6->sin6_addr.s6_addr32[0] == htonl(0xfe800000) && sin6->sin6_addr.s6_addr32[1] == 0) {
                continue;
            }
            if (inet_ntop(AF_INET6, &sin6->sin6_addr, ipv6, (socklen_t)sizeof(ipv6)) != NULL) {
                hasIpv6 = true;
            }
        }
    }
    if (hasIpv6) {
        return strcpy_s(out, outSize, ipv6) == 0;
    }
    return false;
}

/* 按当前假网卡链刷新所有已登记 HCA 的 GID 表：eth 可用 → gid0 写该地址，否则清空 */
static void SyncFakeGidsFromNet()
{
    for (size_t i = 0; i < g_fakeHcas.size(); i++) {
        char ip[64] = {0};
        if (FindFakeIpByEth(g_fakeHcas[i].eth.c_str(), ip, sizeof(ip))) {
            WriteFakeGidAt(g_fakeHcas[i].hca.c_str(), 1, 0, ip);
        } else {
            ClearFakeGids(g_fakeHcas[i].hca.c_str());
        }
    }
}

static void SetupFakeNet(const char* ethName, const char* ipStr)
{
    TeardownFakeNet();
    FakeIfaddr one = {ethName, IFF_UP | IFF_RUNNING, ipStr};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &one, 1);
    SyncFakeGidsFromNet();
}

/* ──────── 假 HCA：名字登记到 libibverbs 设备列表（枚举用），并创建 GID sysfs 目录（HcaToIpByDevGid 用） ──────── */
static bool g_ibvAvailable = false;                 /* libibverbs 是否可加载 */
static bool g_ibvListFail = false;                  /* ibv_get_device_list 是否返回 NULL */
static std::vector<std::string> g_ibvDevNames;      /* ibv_get_device_list 返回的设备名 */
static std::vector<std::string> g_ibvOpenFailNames; /* ibv_open_device 失败的设备名 */
static bool g_ibvMissingSymbol = false;             /* true=libibverbs 缺少必需符号 */
static bool g_ibvUnversionedFail = false; /* true=libibverbs.so 加载失败（模拟无 dev 符号链接） */
static int g_ibvDlopenCount = 0;          /* libibverbs dlopen 调用次数 */
static int g_ibvDlcloseCount = 0;         /* 加载失败分支 dlclose 调用次数 */

static void RegisterFakeHca(const char* hca)
{
    for (size_t i = 0; i < g_ibvDevNames.size(); i++) {
        if (g_ibvDevNames[i] == hca) {
            return;
        }
    }
    g_ibvDevNames.push_back(hca);
}

/* ──────── 创建 /tmp/ut_hca/<hca>/ports/1/gids，并按 eth 的假网卡地址生成 GID ──────── */
static void SetupFakeHca(const char* hca, const char* eth)
{
    RegisterFakeHca(hca);
    char path[512];
    sprintf_s(path, sizeof(path), "/tmp/ut_hca/%s/ports/1/gids", hca);
    EnsureDir(path);
    SetupFakeNetDev(hca, eth);    /* 供 GID 路径读取 device/net 校验网卡状态 */
    SetupFakeNetdevHca(eth, hca); /* 供网卡名→HCA 名反查 */
    /* 默认网卡链路 up：GID 路径要求 carrier/operstate 与 IFF flags 同时满足 */
    WriteFakeSysfsAttr(eth, "carrier", "1");
    WriteFakeSysfsAttr(eth, "operstate", "up");
    /* 登记 HCA→eth 映射：后续假网卡链变化时据此刷新 GID 表 */
    bool found = false;
    for (size_t i = 0; i < g_fakeHcas.size(); i++) {
        if (g_fakeHcas[i].hca == hca) {
            g_fakeHcas[i].eth = eth;
            found = true;
            break;
        }
    }
    if (!found) {
        FakeHcaEntry entry;
        entry.hca = hca;
        entry.eth = eth;
        g_fakeHcas.push_back(entry);
    }
    SyncFakeGidsFromNet();
}

static void TeardownFakeHca()
{
    for (size_t i = 0; i < g_fakeHcas.size(); i++) {
        char path[512];
        sprintf_s(
            path, sizeof(path), "/tmp/ut_sysfs/net/%s/device/infiniband/%s", g_fakeHcas[i].eth.c_str(),
            g_fakeHcas[i].hca.c_str());
        rmdir(path);
    }
    g_ibvDevNames.clear();
    g_fakeHcas.clear();
    char cmd[256];
    sprintf_s(cmd, sizeof(cmd), "rm -rf /tmp/ut_hca");
    system(cmd);
}

/* ──────── Mock HAL ──────── */
static struct dcmi_pcie_info_all g_pi[MAX_NPU_COUNT];
static unsigned int g_pc = 0;
static bool g_visibleMask[MAX_NPU_COUNT];        // true=该 phyId 对运行时可见
static unsigned int g_userDevCnt = 0;            // 本进程可见设备数，即 userId 上界
static unsigned int g_userDevPhy[MAX_NPU_COUNT]; // userId → phyId

extern "C" int mock_pi(int phyId, struct dcmi_pcie_info_all* info)
{
    if (phyId >= 0 && (unsigned int)phyId < g_pc && g_visibleMask[phyId]) {
        *info = g_pi[phyId];
        return 0;
    }
    return -1;
}

/* 模拟 hal_get_userdevid_by_phyid：对照 g_visibleMask 判断可见性 */
extern "C" int mock_userdevid(int phyId, int* userDevId)
{
    if (phyId >= 0 && phyId < (int)MAX_NPU_COUNT && g_visibleMask[phyId]) {
        *userDevId = phyId;
        return 0;
    }
    return -1;
}

/* 模拟 hal_get_visible_device_count：真实实现走 load_dcmi()，UT 环境无法加载 libdcmi.so，须接管 */
extern "C" int mock_visible_dev_count() { return (int)g_userDevCnt; }

/* 模拟 hal_get_phyid_from_userdevid：按 g_userDevPhy 换算，越界即失败 */
extern "C" int mock_phyid_from_userdevid(int userDevId, int* phyId)
{
    if (userDevId >= 0 && (unsigned int)userDevId < g_userDevCnt) {
        *phyId = (int)g_userDevPhy[userDevId];
        return 0;
    }
    return -1;
}

/* 模拟 hal_get_logicid_from_userdevid：identity 映射（logicId 用 phyId 表示） */
extern "C" int mock_logicid_from_userdevid(int userDevId, unsigned int* logicId)
{
    if (userDevId >= 0 && (unsigned int)userDevId < g_userDevCnt) {
        *logicId = g_userDevPhy[userDevId];
        return 0;
    }
    return -1;
}

/* 当前仅Fallback_LogicIdMapping使用：用于区分驱动查询用的是 logicId 还是 phyId */
extern "C" int mock_logicidShifted(int userDevId, unsigned int* logicId)
{
    if (userDevId >= 0 && (unsigned int)userDevId < g_userDevCnt) {
        *logicId = g_userDevPhy[userDevId] + 100U;
        return 0;
    }
    return -1;
}

/* ──────── Mock 驱动拓扑接口 hal_get_topo_info_by_device_id_and_nic_name ──────── */
typedef enum {
    DRIVER_NORMAL,           /* 按 g_topoEntries 查表返回，未命中默认 SELF（驱动宽容） */
    DRIVER_UNKNOWN_NIC_FAIL, /* 未登记（驱动不识别）的网口名返回 -1，如 docker0/veth 等虚拟网口 */
    DRIVER_LOAD_FAIL         /* 全部返回 -1（驱动接口不可用） */
} DriverMode;

typedef struct {
    int phyId;
    std::string nicName;
    int topoType; /* 驱动查询成功的拓扑类型（DCMI_TOPO_TYPE_*，UB=亲和） */
} TopoEntry;

static DriverMode g_driverMode = DRIVER_NORMAL; /* 默认模拟驱动可用 */
static std::vector<TopoEntry> g_topoEntries;    /* 命中表：返回登记的拓扑类型 */
static int g_driverCallCount = 0;

/* 契约：返回 0 表示查询成功、拓扑类型经 *topoType 出参返回；-1=入参非法或驱动接口不可用 */
extern "C" int mock_topo_info(int devId, char* nicName, int nicNameLen, int* topoType)
{
    g_driverCallCount++;
    /* 与真实接口一致：入参非法直接返回 -1 */
    if (devId < 0 || nicName == NULL || nicNameLen <= 0 || topoType == NULL) {
        return -1;
    }
    if (g_driverMode == DRIVER_LOAD_FAIL) {
        return -1;
    }
    int ret = (int)DCMI_TOPO_TYPE_SELF;
    bool matched = false;
    for (size_t i = 0; i < g_topoEntries.size(); i++) {
        if (g_topoEntries[i].phyId == devId && g_topoEntries[i].nicName == nicName) {
            ret = g_topoEntries[i].topoType;
            matched = true;
            break;
        }
    }
    if (!matched && g_driverMode == DRIVER_UNKNOWN_NIC_FAIL) {
        return -1; /* 模拟驱动不认识该网口名（docker0/veth 等虚拟网口查询失败） */
    }
    *topoType = ret;
    return 0;
}

/* ──────── Mock libibverbs（生产代码经 hal_dlopen/hal_dlsym 动态加载） ────────
   设备列表来自 g_ibvDevNames（由 SetupFakeHca 登记）；g_ibvAvailable=false 模拟库缺失，
   g_ibvListFail=true 模拟 ibv_get_device_list 返回 NULL，
   g_ibvOpenFailNames 中的设备模拟 ibv_open_device 失败。 */
static void* g_fakeIbvHandle = (void*)0x1b5;
static void* g_fakeIbvContext = (void*)0x1c7;

extern "C" void** mock_ibv_get_device_list(int* numDevices)
{
    if (g_ibvListFail) {
        return NULL;
    }
    static void* devices[MAX_NPU_COUNT * 2 + 1]; /* 容纳 Fallback_HcaCountCap 的 65 个名字 */
    size_t devCnt = g_ibvDevNames.size();
    if (devCnt > MAX_NPU_COUNT * 2) {
        devCnt = MAX_NPU_COUNT * 2;
    }
    for (size_t i = 0; i < devCnt; i++) {
        devices[i] = const_cast<char*>(g_ibvDevNames[i].c_str());
    }
    devices[devCnt] = NULL;
    if (numDevices != NULL) {
        *numDevices = (int)devCnt;
    }
    return devices;
}

/* 假设备指针即设备名指针，取名字时原样返回 */
extern "C" const char* mock_ibv_get_device_name(void* device) { return static_cast<const char*>(device); }

/* 指定名字的设备模拟打开失败，其余返回假 context */
extern "C" void* mock_ibv_open_device(void* device)
{
    const char* name = static_cast<const char*>(device);
    for (size_t i = 0; i < g_ibvOpenFailNames.size(); i++) {
        if (g_ibvOpenFailNames[i] == name) {
            return NULL;
        }
    }
    return g_fakeIbvContext;
}

extern "C" int mock_ibv_close_device(void* context)
{
    (void)context;
    return 0;
}

extern "C" void mock_ibv_free_device_list(void** deviceList) { (void)deviceList; }

/* 只接管 libibverbs 的加载，其它库（如 libdcmi.so）仍走真实 dlopen/dlsym；
   两个候选库名分别匹配，以覆盖"无 dev 符号链接、仅运行库"的回退命中路径 */
extern "C" void* mock_dlopen_ibv(const char* filename, int flag)
{
    bool isPreferred = (strcmp(filename, "libibverbs.so") == 0);
    bool isFallback = (strcmp(filename, "libibverbs.so.1") == 0);
    if (isPreferred || isFallback) {
        g_ibvDlopenCount++;
        if (!g_ibvAvailable) {
            return NULL;
        }
        return (isPreferred && g_ibvUnversionedFail) ? NULL : g_fakeIbvHandle;
    }
    return dlopen(filename, flag);
}

/* 加载失败分支会关闭句柄：假句柄不能交给真实 dlclose，单独接管并计数 */
extern "C" void mock_dlclose_ibv(void* handle)
{
    (void)handle;
    g_ibvDlcloseCount++;
}

extern "C" void* mock_dlsym_ibv(void* handle, const char* symbol)
{
    if (handle != g_fakeIbvHandle) {
        return dlsym(handle, symbol);
    }
    if (g_ibvMissingSymbol && strcmp(symbol, "ibv_free_device_list") == 0) {
        return NULL;
    }
    if (strcmp(symbol, "ibv_get_device_list") == 0) {
        return (void*)mock_ibv_get_device_list;
    }
    if (strcmp(symbol, "ibv_get_device_name") == 0) {
        return (void*)mock_ibv_get_device_name;
    }
    if (strcmp(symbol, "ibv_open_device") == 0) {
        return (void*)mock_ibv_open_device;
    }
    if (strcmp(symbol, "ibv_close_device") == 0) {
        return (void*)mock_ibv_close_device;
    }
    if (strcmp(symbol, "ibv_free_device_list") == 0) {
        return (void*)mock_ibv_free_device_list;
    }
    return NULL;
}

/* 复位 libibverbs mock 状态与生产侧加载缓存：缓存跨用例存活，复位后用例与执行顺序无关 */
static void ResetIbvMock()
{
    g_ibvAvailable = true;
    g_ibvListFail = false;
    g_ibvMissingSymbol = false;
    g_ibvUnversionedFail = false;
    g_ibvDlopenCount = 0;
    g_ibvDlcloseCount = 0;
    g_ibvDevNames.clear();
    g_ibvOpenFailNames.clear();
    reinit_ibv_ops();
}

class NpuNicAffinityTest : public testing::Test {
protected:
    void SetUp() override
    {
        /* TopoAddrInfoTest 对 hal_dlopen/hal_dlsym 的 mock 导致 load_dcmi()
           缓存了无效函数指针，后序调用会崩溃。注入 mock 接管
           hal_get_device_pcie_info / hal_get_userdevid_by_phyid /
           hal_get_visible_device_count / hal_get_phyid_from_userdevid /
           hal_get_logicid_from_userdevid，完全绕过 load_dcmi() 路径。 */
        g_pc = 0;
        g_userDevCnt = 0;
        g_driverMode = DRIVER_NORMAL;
        g_topoEntries.clear();
        g_driverCallCount = 0;
        g_fakeIfaddrsFail = false;
        MOCKER(hal_get_device_pcie_info).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(mock_pi));
        MOCKER(hal_get_userdevid_by_phyid)
            .stubs()
            .with(mockcpp::any(), mockcpp::any())
            .will(mockcpp::invoke(mock_userdevid));
        MOCKER(hal_get_visible_device_count).stubs().will(mockcpp::invoke(mock_visible_dev_count));
        MOCKER(hal_get_phyid_from_userdevid)
            .stubs()
            .with(mockcpp::any(), mockcpp::any())
            .will(mockcpp::invoke(mock_phyid_from_userdevid));
        MOCKER(hal_get_logicid_from_userdevid)
            .stubs()
            .with(mockcpp::any(), mockcpp::any())
            .will(mockcpp::invoke(mock_logicid_from_userdevid));
        /* 无 XML 回退统一走 mock 驱动查询，不落回真实 libdcmi.so */
        MOCKER(hal_get_topo_info_by_device_id_and_nic_name)
            .stubs()
            .with(mockcpp::any(), mockcpp::any(), mockcpp::any(), mockcpp::any())
            .will(mockcpp::invoke(mock_topo_info));
        /* 生产代码经 hal_dlopen/hal_dlsym 动态加载 libibverbs 枚举 HCA：默认模拟可用，
           设备列表由 SetupFakeHca 登记，设备默认可打开 */
        ResetIbvMock();
        MOCKER(hal_dlopen).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(mock_dlopen_ibv));
        MOCKER(hal_dlsym).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(mock_dlsym_ibv));
        MOCKER(hal_dlclose).stubs().with(mockcpp::any()).will(mockcpp::invoke(mock_dlclose_ibv));

        remove("/tmp/ut_virtualTopology.xml");
        remove("/tmp/ut_virtualTopology_etc.xml");
        system("rm -rf /tmp/ut_sysfs"); /* 清理上个用例残留的假 bond sysfs */
        memset_s(g_pi, sizeof(g_pi), 0, sizeof(g_pi));
        memset(g_visibleMask, 1, sizeof(g_visibleMask)); // all visible by default
        SetupFakeHca("hrn5_0", "eth0");
        SetupFakeNet("eth0", "10.0.0.1");

        /* 注入日志回调，用例中 TOPO_ERR / TOPO_INFO 输出到 stdout */
        g_topo_DlogRecord = TestLogRecord;
        g_topo_CheckLogLevel = TestCheckLogLevel;
    }
    void TearDown() override
    {
        remove("/tmp/ut_virtualTopology.xml");
        remove("/tmp/ut_virtualTopology_etc.xml");
        TeardownFakeHca();
        system("rm -rf /tmp/ut_hca_sym_target"); /* 符号链接用例的真实目录 */
        system("rm -rf /tmp/ut_sysfs");          /* 假 bond sysfs（NET_CLASS_PATH_TEMPLATE） */
        TeardownFakeNet();
        g_ibvAvailable = false;
        g_ibvListFail = false;
        g_ibvMissingSymbol = false;
        g_ibvUnversionedFail = false;
        g_ibvDlopenCount = 0;
        g_ibvDlcloseCount = 0;
        g_ibvDevNames.clear();
        g_ibvOpenFailNames.clear();
        g_topo_DlogRecord = NULL;
        g_topo_CheckLogLevel = NULL;
        GlobalMockObject::verify();
    }
    void WTo(const char* path, const char* c)
    {
        FILE* fp = fopen(path, "w");
        ASSERT_NE(fp, nullptr);
        fputs(c, fp);
        fclose(fp);
    }
    /* 写主路径 /tmp/ut_virtualTopology.xml（对应 XML_PATH） */
    void W(const char* c) { WTo("/tmp/ut_virtualTopology.xml", c); }
    /* 写备用路径 /tmp/ut_virtualTopology_etc.xml（对应 XML_ETC_PATH） */
    void WEtc(const char* c) { WTo("/tmp/ut_virtualTopology_etc.xml", c); }
    /* 设置可见设备映射：ids[i] 即 userId i 对应的 phyId，模拟 ASCEND_RT_VISIBLE_DEVICES=ids */
    void SetVisibleDevices(const std::vector<int>& ids)
    {
        g_userDevCnt = (unsigned int)ids.size();
        memset(g_userDevPhy, 0, sizeof(g_userDevPhy));
        memset(g_visibleMask, 0, sizeof(g_visibleMask));
        for (size_t i = 0; i < ids.size() && i < MAX_NPU_COUNT; i++) {
            if (ids[i] >= 0 && ids[i] < MAX_NPU_COUNT) {
                g_userDevPhy[i] = (unsigned int)ids[i];
                g_visibleMask[(unsigned int)ids[i]] = true;
            }
        }
    }
    /* 配置驱动返回的拓扑类型，默认 DCMI_TOPO_TYPE_UB（网卡与 NPU 亲和） */
    void Affine(int phyId, const char* nicName, int topoType = DCMI_TOPO_TYPE_UB)
    {
        TopoEntry e;
        e.phyId = phyId;
        e.nicName = nicName;
        e.topoType = topoType;
        g_topoEntries.push_back(e);
    }
    void SetDriverMode(DriverMode mode) { g_driverMode = mode; }
    void S(unsigned int npu, unsigned int pcie)
    {
        /* 默认 identity 映射 userId i → phyId i，用例可用 SetVisibleDevices 覆盖 */
        g_userDevCnt = npu;
        memset(g_userDevPhy, 0, sizeof(g_userDevPhy));
        for (unsigned int i = 0; i < npu && i < MAX_NPU_COUNT; i++) {
            g_userDevPhy[i] = i;
        }
        g_pc = pcie;
        if (pcie > 0) {
            MOCKER(hal_get_device_pcie_info)
                .stubs()
                .with(mockcpp::any(), mockcpp::any())
                .will(mockcpp::invoke(mock_pi));
        }
    }
    /* 常用脚手架：单 NPU + 指定 busid 的 PCIe 信息，并清空假网卡链 */
    void SetUpSingleNpuNic(int busid)
    {
        S(1, 1);
        g_pi[0].domain = 0;
        g_pi[0].bdf_busid = busid;
        g_pi[0].bdf_deviceid = 0;
        g_pi[0].bdf_funcid = 0;
        TeardownFakeNet();
    }
    /* GID 解析类用例脚手架：单 NPU，只保留指定 HCA 的 GID 表；
       假网卡链仅保留一张无地址、UP|RUNNING 的 eth0，供 GID 路径的 netdev 校验，且不会自动生成 GID */
    void SetUpGidOnlyHca(const char* hca)
    {
        SetUpSingleNpuNic(3);
        TeardownFakeHca();
        FakeIfaddr netdev = {"eth0", IFF_UP | IFF_RUNNING, NULL};
        BuildFakeIfaddrsChain(&g_fakeIfaddr, &netdev, 1);
        SetupFakeHca(hca, "eth0");
    }
    /* 校验 GetRoceIpFromXml 成功并返回期望 IP */
    void AssertRoceIpOk(unsigned int npuId, const char* expectIp)
    {
        NpuNicIp ip = {0};
        EXPECT_EQ(GetRoceIpFromXml(npuId, &ip), 0);
        EXPECT_STREQ(ip.addr, expectIp);
    }
    /* 校验 GetRoceIpFromXml 失败 */
    void AssertRoceIpFail(unsigned int npuId)
    {
        NpuNicIp ip = {0};
        EXPECT_NE(GetRoceIpFromXml(npuId, &ip), TOPO_SUCCESS);
    }
    void AssertRoceIpFail(unsigned int npuId, TopoAddrResult expectRet)
    {
        NpuNicIp ip = {0};
        EXPECT_EQ(GetRoceIpFromXml(npuId, &ip), expectRet);
    }
};

/* ══════════════════════════════════════════════════════════════
 *  hal_get_topo_info_by_device_id_and_nic_name 封装
 * ══════════════════════════════════════════════════════════════ */

/* 注意：load_dcmiv2_get_topo_info_by_device_id_and_nic_name 的静态缓存
   （dcmi / isInit / 函数指针）跨用例存活，一旦成功加载便无法回到“加载失败”
   状态，因此加载流程合并为单条序列用例 LoadFailThenSuccess。 */

static void* g_fakeDlopenRet = NULL; /* mock hal_dlopen 返回值 */
static void* g_fakeDlsymRet = NULL;  /* mock hal_dlsym 返回值 */
static int g_fakeDlsymCount = 0;
static int g_fakeDcmiRet = DCMI_TOPO_TYPE_UB; /* fake 驱动查询成功时经 *topoType 写出的拓扑类型 */
static int g_fakeDcmiRetCode = 0;             /* fake 驱动返回值：0=成功，非 0=查询失败 */

extern "C" int mock_dcmiv2_topo_info(int devId, char* nicName, int nicNameLen, int* topoType)
{
    if (topoType != NULL) {
        *topoType = g_fakeDcmiRet;
    }
    return g_fakeDcmiRetCode;
}

void* mock_dlopen_topo(const char* filename, int flag)
{
    EXPECT_STREQ(filename, "libdcmi.so");
    return g_fakeDlopenRet;
}

void* mock_dlsym_topo(void* handle, const char* symbol)
{
    if (strcmp(symbol, "dcmiv2_get_topo_info_by_device_id_and_nic_name") == 0) {
        g_fakeDlsymCount++;
        return g_fakeDlsymRet;
    }
    return NULL;
}

class HalTopoInfoTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_topo_DlogRecord = TestLogRecord;
        g_topo_CheckLogLevel = TestCheckLogLevel;
    }
    void TearDown() override
    {
        g_topo_DlogRecord = NULL;
        g_topo_CheckLogLevel = NULL;
        GlobalMockObject::verify();
    }
};

/* 入参校验先于 dlopen，直接调用封装即可，无副作用 */
TEST_F(HalTopoInfoTest, InvalidParams)
{
    int topoType = 0;
    char nicName[16] = "eth0";
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(-1, nicName, 4, &topoType), -1);
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, NULL, 4, &topoType), -1);
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 0, &topoType), -1);
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 4, NULL), -1);
}

/* 单条序列覆盖：dlopen 失败 → dlsym 失败 → 查询失败 → 加载成功 → 缓存生效 */
TEST_F(HalTopoInfoTest, LoadFailThenSuccess)
{
    char nicName[16] = "eth0";
    int topoType = 0;

    MOCKER(hal_dlopen).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(mock_dlopen_topo));
    MOCKER(hal_dlsym).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(mock_dlsym_topo));

    /* ① dlopen 失败 → -1，且不会走到 dlsym */
    g_fakeDlopenRet = NULL;
    g_fakeDlsymCount = 0;
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 4, &topoType), -1);
    EXPECT_EQ(g_fakeDlsymCount, 0);

    /* ② dlopen 成功但 dlsym 失败 → -1 */
    g_fakeDlopenRet = (void*)0x1;
    g_fakeDlsymRet = NULL;
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 4, &topoType), -1);
    EXPECT_EQ(g_fakeDlsymCount, 1);

    /* ③ 加载成功但 dcmi 查询失败 → -1 */
    g_fakeDlsymRet = (void*)mock_dcmiv2_topo_info;
    g_fakeDcmiRetCode = -1;
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 4, &topoType), -1);
    EXPECT_EQ(g_fakeDlsymCount, 2);

    /* ④ 查询成功：返回 0，拓扑类型经 *topoType 出参返回 */
    g_fakeDcmiRetCode = 0;
    g_fakeDcmiRet = DCMI_TOPO_TYPE_UB;
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 4, &topoType), 0);
    EXPECT_EQ(topoType, DCMI_TOPO_TYPE_UB);
    EXPECT_EQ(g_fakeDlsymCount, 2);

    /* ⑤ 静态缓存生效：再次调用不再 dlsym，直接走已加载的函数指针 */
    g_fakeDcmiRet = DCMI_TOPO_TYPE_PHB;
    EXPECT_EQ(hal_get_topo_info_by_device_id_and_nic_name(0, nicName, 4, &topoType), 0);
    EXPECT_EQ(topoType, DCMI_TOPO_TYPE_PHB);
    EXPECT_EQ(g_fakeDlsymCount, 2);
}

/* ══════════════════════════════════════════════════════════════
 *  PCIE 格式
 * ══════════════════════════════════════════════════════════════ */

TEST_F(NpuNicAffinityTest, PCIE_1Bridge_1Nic_2Npu)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;
    g_pi[1].bdf_deviceid = 0;
    g_pi[1].bdf_funcid = 0;
    S(2, 2);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

TEST_F(NpuNicAffinityTest, PCIE_MultiBridge_4Group)
{
    S(16, 16);
    unsigned int bus[] = {3, 4, 5, 6, 0xc, 0xd, 0xe, 0xf, 0x14, 0x15, 0x16, 0x17, 0x1e, 0x1f, 0x20, 0x21};
    for (int i = 0; i < 16; i++) {
        g_pi[i].domain = 0;
        g_pi[i].bdf_busid = bus[i];
    }
    W("<system version=\"1\">\n"
      "<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "  <pci busid=\"0000:02:00.0\">\n    <nic>\n      <net name=\"xscale_3\"/>\n    </nic>\n  </pci>\n"
      "  <pci busid=\"0000:03:00.0\"/>\n  <pci busid=\"0000:04:00.0\"/>\n"
      "  <pci busid=\"0000:05:00.0\"/>\n  <pci busid=\"0000:06:00.0\"/>\n"
      "</pci>\n"
      "<pci busid=\"0000:10:00.0\">\n"
      "  <pci busid=\"0000:11:00.0\">\n    <nic>\n      <net name=\"xscale_4\"/>\n    </nic>\n  </pci>\n"
      "  <pci busid=\"0000:0c:00.0\"/>\n  <pci busid=\"0000:0d:00.0\"/>\n"
      "  <pci busid=\"0000:0e:00.0\"/>\n  <pci busid=\"0000:0f:00.0\"/>\n"
      "</pci>\n</cpu>\n"
      "<cpu numaid=\"1\">\n"
      "<pci busid=\"0000:20:00.0\">\n"
      "  <pci busid=\"0000:21:00.0\">\n    <nic>\n      <net name=\"xscale_1\"/>\n    </nic>\n  </pci>\n"
      "  <pci busid=\"0000:14:00.0\"/>\n  <pci busid=\"0000:15:00.0\"/>\n"
      "  <pci busid=\"0000:16:00.0\"/>\n  <pci busid=\"0000:17:00.0\"/>\n"
      "</pci>\n"
      "<pci busid=\"0000:30:00.0\">\n"
      "  <pci busid=\"0000:31:00.0\">\n    <nic>\n      <net name=\"xscale_2\"/>\n    </nic>\n  </pci>\n"
      "  <pci busid=\"0000:1e:00.0\"/>\n  <pci busid=\"0000:1f:00.0\"/>\n"
      "  <pci busid=\"0000:20:00.0\"/>\n  <pci busid=\"0000:21:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    SetupFakeHca("xscale_1", "eth0");
    SetupFakeHca("xscale_2", "eth0");
    SetupFakeHca("xscale_3", "eth0");
    SetupFakeHca("xscale_4", "eth0");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* NPU 以非自闭合 <pci busid="..."></pci> 形式出现 */
TEST_F(NpuNicAffinityTest, PCIE_NpuNonSelfClose)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;
    g_pi[1].bdf_deviceid = 0;
    g_pi[1].bdf_funcid = 0;
    S(2, 2);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\">\n</pci>\n"
      "<pci busid=\"0000:04:00.0\">\n</pci>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* PCIE 多层嵌套：只顶层 Bridge 建组 */
TEST_F(NpuNicAffinityTest, PCIE_NestedDepth)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 4;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:00.0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<pci busid=\"0000:02:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</pci>\n</pci>\n"
      "</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 空 Bridge（无 NIC）：应该返回 -1 */
TEST_F(NpuNicAffinityTest, PCIE_EmptyBridge)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* ══════════════════════════════════════════════════════════════
 *  UB 格式
 * ══════════════════════════════════════════════════════════════ */

TEST_F(NpuNicAffinityTest, UB_1Group)
{
    S(2, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n<npu chipphyid=\"1\"/>\n"
      "</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

TEST_F(NpuNicAffinityTest, UB_2Group)
{
    SetupFakeHca("hrn5_1", "eth0");
    S(4, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n<npu chipphyid=\"1\"/>\n</ub>\n"
      "<ub>\n<nic>\n<net name=\"hrn5_1\"/>\n</nic>\n"
      "<npu chipphyid=\"2\"/>\n<npu chipphyid=\"3\"/>\n</ub>\n"
      "</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
    AssertRoceIpOk(2, "10.0.0.1");
}

TEST_F(NpuNicAffinityTest, UB_NpuNonSelfClose)
{
    S(2, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\">\n</npu>\n"
      "<npu chipphyid=\"1\">\n</npu>\n"
      "</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* NIC 在子 ub 内：不应单独建组 */
TEST_F(NpuNicAffinityTest, UB_NicInSubUb)
{
    S(2, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n</ub>\n"
      "<npu chipphyid=\"0\"/>\n<npu chipphyid=\"1\"/>\n"
      "</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* ══════════════════════════════════════════════════════════════
 *  异常 / 边界
 * ══════════════════════════════════════════════════════════════ */

TEST_F(NpuNicAffinityTest, Error_FileNotFound) { AssertRoceIpFail(0); }

TEST_F(NpuNicAffinityTest, Error_EmptyFile)
{
    W("");
    AssertRoceIpFail(0);
}

TEST_F(NpuNicAffinityTest, Error_NoNic)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;
    g_pi[1].bdf_deviceid = 0;
    g_pi[1].bdf_funcid = 0;
    S(2, 2);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n<pci busid=\"0000:01:00.0\">\n"
      "<pci busid=\"0000:02:00.0\"/>\n<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

TEST_F(NpuNicAffinityTest, Error_WithComments)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;
    g_pi[1].bdf_deviceid = 0;
    g_pi[1].bdf_funcid = 0;
    S(2, 2);
    W("<!-- comment -->\n<system version=\"1.0\">\n<cpu numaid=\"0\">\n<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 多标签同行：<nic><net name="x"/></nic> 在一行 */
TEST_F(NpuNicAffinityTest, MultiTagSameLine)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;
    g_pi[1].bdf_deviceid = 0;
    g_pi[1].bdf_funcid = 0;
    S(2, 2);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic><net name=\"hrn5_0\"/></nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* ══════════════════════════════════════════════════════════════
 *  异常 XML 格式（解析器鲁棒性）
 * ══════════════════════════════════════════════════════════════ */

/* 多余闭合标签：无对应开标签 */
TEST_F(NpuNicAffinityTest, Malformed_ExtraCloseTag)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "</pci>\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 未知标签：解析器应跳过，不影响后续正常标签 */
TEST_F(NpuNicAffinityTest, Malformed_UnknownTag)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<foo bar=\"x\"/>\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 属性无引号：ExtractAttrs 跳过该属性，不崩溃 */
TEST_F(NpuNicAffinityTest, Malformed_AttrNoQuote)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=0000:03:00.0>\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 属性无值：ExtractAttrs 跳过，不崩溃 */
TEST_F(NpuNicAffinityTest, Malformed_AttrNoValue)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid>\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 不完整的标签（缺 >）：strchr 返回 NULL，跳过该行 */
TEST_F(NpuNicAffinityTest, Malformed_IncompleteTag)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"\n"
      "</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* 空标签：<> 或 </>，GetTagName 返回空，跳过 */
TEST_F(NpuNicAffinityTest, Malformed_EmptyTag)
{
    S(2, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<>\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n"
      "</ub>\n</>\n"
      "</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* ══════════════════════════════════════════════════════════════
 *  空参数
 * ══════════════════════════════════════════════════════════════ */

TEST_F(NpuNicAffinityTest, NullParams)
{
    EXPECT_NE(GetRoceIpFromXml(0, NULL), TOPO_SUCCESS);
    EXPECT_NE(GetRoceIpFromXml(-1, NULL), TOPO_SUCCESS);
}

/* ══════════════════════════════════════════════════════════════
 *  ASCEND_RT_VISIBLE_DEVICES 非连续可见
 * ══════════════════════════════════════════════════════════════ */

TEST_F(NpuNicAffinityTest, VisibleDevices_NonContiguous_PCIE)
{
    /* 模拟 ASCEND_RT_VISIBLE_DEVICES=0,3,7：8 张 NPU 只暴露 3 张，ID 不连续 */
    S(8, 8);
    SetVisibleDevices({0, 3, 7});

    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3; /* → "0000:03:00.0" */
    g_pi[3].domain = 0;
    g_pi[3].bdf_busid = 7; /* → "0000:07:00.0" */
    g_pi[7].domain = 0;
    g_pi[7].bdf_busid = 10; /* → "0000:0a:00.0" */

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "<pci busid=\"0000:07:00.0\"/>\n"
      "<pci busid=\"0000:0a:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    /* 可见的 NPU 能正确匹配到 NIC */
    AssertRoceIpOk(0, "10.0.0.1");
    AssertRoceIpOk(3, "10.0.0.1");
    AssertRoceIpOk(7, "10.0.0.1");

    /* 不可见的 NPU 获取不到 IP */
    AssertRoceIpFail(1);
    AssertRoceIpFail(2);
    AssertRoceIpFail(4);
    AssertRoceIpFail(5);
    AssertRoceIpFail(6);
}

/* UB 格式 + 非连续可见：验证 HandleNpuTag 中的 hal_get_userdevid_by_phyid 过滤 */
TEST_F(NpuNicAffinityTest, VisibleDevices_NonContiguous_UB)
{
    S(8, 0);
    SetVisibleDevices({0, 3, 7});

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n<npu chipphyid=\"3\"/>\n<npu chipphyid=\"7\"/>\n"
      "<npu chipphyid=\"1\"/>\n<npu chipphyid=\"2\"/>\n"
      "</ub>\n</cpu>\n</system>\n");

    /* 可见的 NPU 能匹配到 NIC */
    AssertRoceIpOk(0, "10.0.0.1");
    AssertRoceIpOk(3, "10.0.0.1");
    AssertRoceIpOk(7, "10.0.0.1");
    /* 不可见的 NPU 不会加入亲和分组，应获取不到 IP */
    AssertRoceIpFail(1);
    AssertRoceIpFail(2);
}

/* name 为 eth 名：NameToIp 先尝试 EthToIp 直接解析 */
TEST_F(NpuNicAffinityTest, NameIsEthName)
{
    S(2, 2);
    SetVisibleDevices({0, 1});
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;

    /* XML 中 net name 直接用 eth0，不走 HCA 路径 */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    /* EthToIp("eth0") 应通过 getifaddrs mock 拿到 10.0.0.1 */
    AssertRoceIpOk(0, "10.0.0.1");
    AssertRoceIpOk(1, "10.0.0.1");
}

/* eth 名 + TopoAddrInfoGet 端到端 */
TEST_F(NpuNicAffinityTest, NameIsEthName_TopoAddrInfoGet)
{
    S(2, 2);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    unsigned int mainboardId = MAIN_BOARD_ID_CARD_NOMESH;
    char drvPath[256] = "/usr/local/Ascend2";
    dcmi_urma_eid_info_t eidList[MAX_EID_NUM];
    memset_s(eidList, sizeof(eidList), 0, sizeof(eidList));
    size_t eidNum = 0;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboardId)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drvPath, strlen(drvPath)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(hal_get_eid_list_by_phy_id)
        .stubs()
        .with(mockcpp::any(), outBoundP(eidList, eidNum * sizeof(dcmi_urma_eid_info_t)), outBoundP(&eidNum))
        .will(returnValue(0));

    char buf[4096] = {0};
    size_t bufSize = sizeof(buf);
    ASSERT_EQ(TopoAddrInfoGet(0, buf, &bufSize), 0);
    /* ETH name 也能在端到端流程中正确解析出 IP（NIC 名不写入 JSON，只校验地址） */
    EXPECT_NE(strstr(buf, "\"addr\": \"10.0.0.1\""), nullptr);
}

/* ══════════════════════════════════════════════════════════════
 *  端到端：TopoAddrInfoGet 全流程（非连续可见设备）
 * ══════════════════════════════════════════════════════════════ */

/* 校验 TopoAddrInfoGet 输出的 JSON 中包含所有预期字段 */
static void AssertJsonContains(const char* json, const char* const expectFields[], const std::string& desc)
{
    for (int i = 0; expectFields[i] != nullptr; i++) {
        EXPECT_NE(strstr(json, expectFields[i]), nullptr) << desc << " JSON 应包含: " << expectFields[i];
    }
}

/* 校验 TopoAddrInfoGet 输出的 JSON 中不包含某字段 */
static void AssertJsonNotContains(const char* json, const char* field, const std::string& desc)
{
    EXPECT_EQ(strstr(json, field), nullptr) << desc << " JSON 不应包含: " << field;
}

/* ROCE 层预期字段（phyId 可见时） */
static const char* g_roceJsonFields[]
    = {"\"net_layer\": 3",       "\"net_instance_id\": \"cluster\"", "\"net_type\": \"CLOS\"", "\"rank_addr_list\":",
       "\"addr\": \"10.0.0.1\"", "\"plane_id\": \"plane0\"",         "\"ports\": [\"d2h\"]",   nullptr};

/* RootInfo 层预期字段 */
static const char* g_rootInfoJsonFields[]
    = {"\"version\": \"2.0\"", "\"rank_count\": 1", "\"rank_list\":", "\"device_id\":", "\"local_id\":", nullptr};

/* ══════════════════════════════════════════════════════════════
 *  全量 mainboard × PCIE/UB × 可见模式 正交覆盖
 * ══════════════════════════════════════════════════════════════ */

struct TopoParam {
    unsigned int mainboardId;
    const char* name;
    bool isCard;   // true→hal_get_eid_list, false→HalGetUBEntityList+hal_get_spod_info
    bool isPcie;   // true→PCIE XML, false→UB XML
    bool isSparse; // true→{0,3,7}, false→全量 {0..7}
};

std::ostream& operator<<(std::ostream& os, const TopoParam& p)
{
    return os << p.name << "_" << (p.isPcie ? "PCIE" : "UB") << "_" << (p.isSparse ? "Sparse" : "All");
}

/* 构建 XML 字符串 */
static std::string BuildXml(bool isPcie, const std::vector<int>& ids)
{
    std::string xml;
    if (isPcie) {
        xml = "<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
              "<pci busid=\"0000:01:00.0\">\n"
              "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n";
        for (int id : ids) {
            char buf[64];
            (void)sprintf_s(buf, sizeof(buf), "<pci busid=\"0000:%02x:00.0\"/>\n", 3 + id);
            xml += buf;
        }
        xml += "</pci>\n</cpu>\n</system>\n";
    } else {
        xml = "<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
              "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n";
        for (int id : ids) {
            char buf[64];
            (void)sprintf_s(buf, sizeof(buf), "<npu chipphyid=\"%d\"/>\n", id);
            xml += buf;
        }
        xml += "</ub>\n</cpu>\n</system>\n";
    }
    return xml;
}

class TopoAddrInfoAllMainboardTest : public NpuNicAffinityTest, public testing::WithParamInterface<TopoParam> {};

TEST_P(TopoAddrInfoAllMainboardTest, EndToEnd)
{
    const TopoParam& param = GetParam();
    std::vector<int> visibleIds = param.isSparse ? std::vector<int>{0, 3, 7} : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7};

    S(8, param.isPcie ? 8 : 0);
    SetVisibleDevices(visibleIds);

    /* PCIE 信息：busId = 3 + phyId */
    if (param.isPcie) {
        for (int id : visibleIds) {
            g_pi[id].domain = 0;
            g_pi[id].bdf_busid = 3 + id;
        }
    }

    std::string xml = BuildXml(param.isPcie, visibleIds);
    W(xml.c_str());

    /* 产品层 mock */
    {
        unsigned int mid = param.mainboardId;
        char drvPath[256] = "/usr/local/Ascend2";
        MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mid)).will(returnValue(0));
        MOCKER(hal_get_driver_install_path)
            .stubs()
            .with(outBoundP(drvPath, strlen(drvPath)), mockcpp::any())
            .will(returnValue(0));
        if (param.isCard) {
            dcmi_urma_eid_info_t eidList[MAX_EID_NUM];
            memset_s(eidList, sizeof(eidList), 0, sizeof(eidList));
            size_t eidNum = 0;
            MOCKER(hal_get_eid_list_by_phy_id)
                .stubs()
                .with(mockcpp::any(), outBoundP(eidList, eidNum * sizeof(dcmi_urma_eid_info_t)), outBoundP(&eidNum))
                .will(returnValue(0));
        } else {
            /* server/pod 用空 UEList + spod_info，
               ProcessLayer 中非 ROCE 层的循环因 ueNum=0 直接跳过，不会空指针。 */
            UEList ueList;
            memset_s(&ueList, sizeof(ueList), 0, sizeof(ueList));

            struct dcmi_spod_info spinfo;
            memset_s(&spinfo, sizeof(spinfo), 0, sizeof(spinfo));
            spinfo.sdid = 0;
            spinfo.super_pod_size = 128;
            spinfo.super_pod_id = 1;
            spinfo.server_index = 1;

            MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
            MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));
        }
    }

    /* 可见 NPU → ROCE 层完整 */
    for (int id : visibleIds) {
        char buf[8192] = {0};
        size_t bufSize = sizeof(buf);
        ASSERT_EQ(TopoAddrInfoGet(id, buf, &bufSize), 0);
        AssertJsonContains(buf, g_rootInfoJsonFields, std::string(param.name) + " phyId=" + std::to_string(id));
        AssertJsonContains(buf, g_roceJsonFields, std::string(param.name) + " phyId=" + std::to_string(id));
    }

    /* 不可见 NPU → 无 ROCE 层 */
    for (int id = 0; id < 8; id++) {
        if (std::find(visibleIds.begin(), visibleIds.end(), id) != visibleIds.end()) {
            continue;
        }
        char buf[8192] = {0};
        size_t bufSize = sizeof(buf);
        ASSERT_EQ(TopoAddrInfoGet(id, buf, &bufSize), 0);
        AssertJsonNotContains(
            buf, "\"addr\": \"10.0.0.1\"", std::string(param.name) + " (invis) phyId=" + std::to_string(id));
    }
}

/* 四正交：All/PCIE + All/UB + Sparse/PCIE + Sparse/UB */
#define MB4(mainboardId, name, isCard)                                                 \
    {mainboardId, name, isCard, true, false}, {mainboardId, name, isCard, true, true}, \
        {mainboardId, name, isCard, false, false},                                     \
    {                                                                                  \
        mainboardId, name, isCard, false, true                                         \
    }

static const TopoParam g_allTopoParams[] = {
    /* ─── Card ─── */
    MB4(MAIN_BOARD_ID_CARD_NOMESH, "CARD_NOMESH", true), MB4(MAIN_BOARD_ID_CARD_2PMESH, "CARD_2PMESH", true),
    MB4(MAIN_BOARD_ID_CARD_4PMESH, "CARD_4PMESH", true),
    /* ─── Server ───
     * 说明：SERVER_TYPE1(0x23) 的 g_netInfoList 条目未初始化 instanceIdFunc，
     * ProcessLayer 调用 NULL 函数指针会崩溃。属于产品侧数据缺陷，暂不覆盖。 */
    MB4(MAIN_BOARD_ID_SERVER_8PMESH, "SERVER_8PMESH", false),
    MB4(MAIN_BOARD_ID_SERVER_8PMESH_UBOE, "SERVER_8PMESH_UBOE", false),
    MB4(MAIN_BOARD_ID_SERVER_8PMESH_NOSP, "SERVER_8PMESH_NOSP", false),
    MB4(MAIN_BOARD_ID_SERVER_8PMESH_NOSP_UBOE, "SERVER_8PMESH_NOSP_UBOE", false),
    MB4(MAIN_BOARD_ID_SERVER_350L, "SERVER_350L", false), MB4(MAIN_BOARD_ID_SERVER_550EL_100, "SERVER_550_100", false),
    MB4(MAIN_BOARD_ID_SERVER_550EL_200, "SERVER_550_200", false),
    MB4(MAIN_BOARD_ID_SERVER_650E_4P, "SERVER_650E_4P", false),
    /* ─── Pod ─── */
    MB4(MAIN_BOARD_ID_POD, "POD", false), MB4(MAIN_BOARD_ID_POD_2D, "POD_2D", false),
    MB4(MAIN_BOARD_ID_POD_FLEX, "POD_FLEX", false), MB4(MAIN_BOARD_ID_POD_FLEX_RTP, "POD_FLEX_RTP", false)};

INSTANTIATE_TEST_SUITE_P(VisibleDevices_Contiguity, TopoAddrInfoAllMainboardTest, testing::ValuesIn(g_allTopoParams));

/* ─── 多组 UB XML 端到端验证 ─── */
TEST_F(NpuNicAffinityTest, MultiGroupUbAffinity)
{
    /* 构造 8 组 fake 网络接口 */
    const char* nicNames[] = {"ens0f0", "ens1f0", "ens0f1", "ens1f1", "ens0f2", "ens1f2", "ens0f3", "ens1f3"};
    struct ifaddrs* head = NULL;
    for (int i = 0; i < 8; i++) {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa->ifa_next = head;
        ifa->ifa_name = strdup(nicNames[i]);
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in* sin = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
        sin->sin_family = AF_INET;
        char ip[16];
        sprintf_s(ip, sizeof(ip), "10.0.%d.%d", i / 4, (i % 4) + 1);
        inet_pton(AF_INET, ip, &sin->sin_addr);
        ifa->ifa_addr = (struct sockaddr*)sin;
        head = ifa;
    }
    TeardownFakeNet();
    g_fakeIfaddr = head;
    for (int i = 0; i < 8; i++) {
        SetupFakeHca(nicNames[i], nicNames[i]); /* 每个 eth 名对应一张可用 HCA，供网卡名过滤 */
    }

    S(8, 0);
    W("<system version=\"1.0\" description=\"npu nic switch stand by\">\n"
      "<cpu numaid=\"0\">\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens0f0\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens1f0\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"0\"/></ub>\n"
      "</ub>\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens1f0\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens0f0\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"1\"/></ub>\n"
      "</ub>\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens0f1\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens1f1\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"2\"/></ub>\n"
      "</ub>\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens0f1\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens1f1\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"3\"/></ub>\n"
      "</ub>\n"
      "</cpu>\n"
      "<cpu numaid=\"1\">\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens0f2\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens1f2\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"4\"/></ub>\n"
      "</ub>\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens1f2\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens0f2\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"5\"/></ub>\n"
      "</ub>\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens0f3\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens1f3\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"6\"/></ub>\n"
      "</ub>\n"
      "<ub busid=\"\">\n"
      "<ub> <nic><net name=\"ens0f3\" /></nic></ub>\n"
      "<ub> <nic><net name=\"ens1f3\" /></nic></ub>\n"
      "<ub><npu chipphyid=\"7\"/></ub>\n"
      "</ub>\n"
      "</cpu>\n"
      "</system>\n");

    /* 每个 NPU 应从自己的亲和组中分配到 NIC，且取到正确的 IP */
    /* 去重后 8 个 NIC 各占一个 nicIdx，全局游标逐一分配 */
    const char* expectedIps[8] = {
        "10.0.0.1", // NPU0 → ens0f0
        "10.0.0.2", // NPU1 → ens1f0
        "10.0.0.3", // NPU2 → ens0f1
        "10.0.0.4", // NPU3 → ens1f1
        "10.0.1.1", // NPU4 → ens0f2
        "10.0.1.2", // NPU5 → ens1f2
        "10.0.1.3", // NPU6 → ens0f3
        "10.0.1.4", // NPU7 → ens1f3
    };
    for (int i = 0; i < 8; i++) {
        NpuNicIp ip = {0};
        ASSERT_EQ(GetRoceIpFromXml(i, &ip), 0);
        EXPECT_STREQ(ip.addr, expectedIps[i]);
    }
}

/* ─── PCIE 多组 XML 端到端验证（含去重） ─── */
TEST_F(NpuNicAffinityTest, MultiGroupPcieAffinity)
{
    /* 6 个唯一 NIC 名，各配唯一 IP */
    const char* nicNames[] = {"ens0f0", "ens1f0", "ens0f2", "ens1f2", "ens0f3", "ens1f3"};
    const char* fakeIps[] = {"10.0.0.1", "10.0.0.2", "10.0.1.1", "10.0.1.2", "10.0.1.3", "10.0.1.4"};
    struct ifaddrs* head = NULL;
    for (int i = 0; i < 6; i++) {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ASSERT_NE(ifa, nullptr);
        ifa->ifa_next = head;
        ifa->ifa_name = strdup(nicNames[i]);
        ASSERT_NE(ifa->ifa_name, nullptr);
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in* sin = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
        ASSERT_NE(sin, nullptr);
        sin->sin_family = AF_INET;
        inet_pton(AF_INET, fakeIps[i], &sin->sin_addr);
        ifa->ifa_addr = (struct sockaddr*)sin;
        head = ifa;
    }
    TeardownFakeNet();
    g_fakeIfaddr = head;
    for (int i = 0; i < 6; i++) {
        SetupFakeHca(nicNames[i], nicNames[i]); /* 每个 eth 名对应一张可用 HCA，供网卡名过滤 */
    }

    /* PCIE BDF 信息：busId = 3 + phyId */
    for (int i = 0; i < 8; i++) {
        g_pi[i].domain = 0;
        g_pi[i].bdf_busid = 3 + i;
        g_pi[i].bdf_deviceid = 0;
        g_pi[i].bdf_funcid = 0;
    }
    S(8, 8);

    /* XML: 4 个 Bridge 分布在 2 个 CPU socket，
       Bridge 2 的 NIC 与 Bridge 1 同名，验证去重 */
    W("<system version=\"1.0\">\n"
      "<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"ens0f0\"/>\n</nic>\n"
      "<nic>\n<net name=\"ens1f0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n"
      "<pci busid=\"0000:00:02.0\">\n"
      "<nic>\n<net name=\"ens0f0\"/>\n</nic>\n"
      "<nic>\n<net name=\"ens1f0\"/>\n</nic>\n"
      "<pci busid=\"0000:05:00.0\"/>\n"
      "<pci busid=\"0000:06:00.0\"/>\n"
      "</pci>\n"
      "</cpu>\n"
      "<cpu numaid=\"1\">\n"
      "<pci busid=\"0000:00:03.0\">\n"
      "<nic>\n<net name=\"ens0f2\"/>\n</nic>\n"
      "<nic>\n<net name=\"ens1f2\"/>\n</nic>\n"
      "<pci busid=\"0000:07:00.0\"/>\n"
      "<pci busid=\"0000:08:00.0\"/>\n"
      "</pci>\n"
      "<pci busid=\"0000:00:04.0\">\n"
      "<nic>\n<net name=\"ens0f3\"/>\n</nic>\n"
      "<nic>\n<net name=\"ens1f3\"/>\n</nic>\n"
      "<pci busid=\"0000:09:00.0\"/>\n"
      "<pci busid=\"0000:0a:00.0\"/>\n"
      "</pci>\n"
      "</cpu>\n"
      "</system>\n");

    /* 去重后 nicIdx: {0:ens0f0, 1:ens1f0, 2:ens0f2, 3:ens1f2, 4:ens0f3, 5:ens1f3}
       Group 0/1 共享 nicIdx {0,1}，Group 2 用 {2,3}，Group 3 用 {4,5} */
    const char* expectedIps[8] = {
        "10.0.0.1", // NPU 0 → ens0f0
        "10.0.0.2", // NPU 1 → ens1f0
        "10.0.0.1", // NPU 2 → ens0f0 (去重同 nicIdx 0)
        "10.0.0.2", // NPU 3 → ens1f0 (去重同 nicIdx 1)
        "10.0.1.1", // NPU 4 → ens0f2
        "10.0.1.2", // NPU 5 → ens1f2
        "10.0.1.3", // NPU 6 → ens0f3
        "10.0.1.4", // NPU 7 → ens1f3
    };
    for (int i = 0; i < 8; i++) {
        NpuNicIp ip = {0};
        ASSERT_EQ(GetRoceIpFromXml(i, &ip), 0);
        EXPECT_STREQ(ip.addr, expectedIps[i]);
    }
}

/* ══════════════════════════════════════════════════════════════
 *  ProcessLayerRoce 入口
 * ══════════════════════════════════════════════════════════════ */

TEST_F(NpuNicAffinityTest, ProcessLayerRoce_Success)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_EQ(ProcessLayerRoce(0, &layer), 0);
    EXPECT_EQ(layer.net_layer, 3);
    EXPECT_STREQ(layer.net_type, "CLOS");
    EXPECT_STREQ(layer.net_instance_id, "cluster");
    EXPECT_EQ(layer.addr_count, 1);
    EXPECT_STREQ(layer.rank_addr_list[0].addr, "10.0.0.1");
    EXPECT_STREQ(layer.rank_addr_list[0].addr_type, "IPV4");
    EXPECT_STREQ(layer.rank_addr_list[0].plane_id, "plane0");
    EXPECT_STREQ(layer.rank_addr_list[0].ports[0], "d2h");
}

TEST_F(NpuNicAffinityTest, ProcessLayerRoce_Ipv6Fallback)
{
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    S(1, 1);
    TeardownFakeNet();
    {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa->ifa_next = NULL;
        ifa->ifa_name = strdup("eth0");
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in6* sin6 = (struct sockaddr_in6*)calloc(1, sizeof(struct sockaddr_in6));
        sin6->sin6_family = AF_INET6;
        inet_pton(AF_INET6, "2001:db8::1", &sin6->sin6_addr);
        ifa->ifa_addr = (struct sockaddr*)sin6;
        g_fakeIfaddr = ifa;
        SyncFakeGidsFromNet(); /* 手工构造假网卡链后同步 GID 表 */
    }
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_EQ(ProcessLayerRoce(0, &layer), 0);
    EXPECT_EQ(layer.addr_count, 1);
    EXPECT_STREQ(layer.rank_addr_list[0].addr, "2001:db8::1");
    EXPECT_STREQ(layer.rank_addr_list[0].addr_type, "IPV6");
}

TEST_F(NpuNicAffinityTest, ProcessLayerRoce_FileNotFound)
{
    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_NE(ProcessLayerRoce(0, &layer), TOPO_SUCCESS);
}

/* ══════════════════════════════════════════════════════════════
 *  容灾用例：NIC/NPU 设备挂掉时功能正常
 * ══════════════════════════════════════════════════════════════ */

/* NIC 故障：HCA sysfs 目录不存在 */
TEST_F(NpuNicAffinityTest, Nic_HcaSysfsMissing)
{
    TeardownFakeHca(); /* 清除 SetUp 创建的 hrn5_0 HCA 目录 */
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* NIC 故障：HCA 目录存在但 GID 表为空 */
TEST_F(NpuNicAffinityTest, Nic_HcaSysfsEmptyDir)
{
    TeardownFakeHca();
    system("mkdir -p /tmp/ut_hca/hrn5_0/ports/1/gids"); /* 只创空目录，不放 GID 项 */
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 单 NPU（BDF=0000:03:00.0）+ 指定 NIC 名的 PCIE XML，用于 GID 解析类用例 */
static std::string SingleNicPcieXml(const char* nicName)
{
    std::string xml = "<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
                      "<pci busid=\"0000:00:01.0\">\n"
                      "<nic>\n<net name=\"";
    xml += nicName;
    xml += "\"/>\n</nic>\n<pci busid=\"0000:03:00.0\"/>\n</pci>\n</cpu>\n</system>\n";
    return xml;
}

/* GID 为 v4-mapped（::ffff:a.b.c.d）时取内嵌 IPv4，且优先于 IPv6 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidV4MappedPreferred)
{
    SetUpGidOnlyHca("gid_hca");
    /* 先写 IPv6 再写 v4-mapped；GID 文本与 sysfs 的展开形式一致 */
    WriteFakeGidAt("gid_hca", 1, 0, "2001:db8::1");
    WriteFakeGidAt("gid_hca", 1, 1, "0000:0000:0000:0000:0000:ffff:0a00:0002");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.2");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 环回 GID（::1）被过滤：不参与 IPv6 回退 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipLoopback)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "::1");
    WriteFakeGidAt("gid_hca", 1, 1, "2001:db8::1");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::1");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* 全零 GID 与 IPv4 环回（::ffff:127.0.0.0/8）均被过滤 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipZeroAndV4Loopback)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "::");
    WriteFakeGidAt("gid_hca", 1, 1, "::ffff:127.0.0.1");
    WriteFakeGidAt("gid_hca", 1, 2, "2001:db8::3");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::3");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* 只剩链路本地 GID（fe80::）时视为不可用，与 eth 路径一致 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidOnlyLinkLocal)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "::1");
    WriteFakeGidAt("gid_hca", 1, 1, "fe80::1");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 多端口 HCA：逐端口扫描 GID，任一端口有可用地址即可解析 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidMultiPort)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "::1");                                     /* port1 仅有环回 */
    WriteFakeGidAt("gid_hca", 2, 0, "0000:0000:0000:0000:0000:ffff:0a00:0004"); /* port2 → 10.0.0.4 */
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.4");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 跨端口择优：端口1有可用 IPv6、端口2有 v4-mapped IPv4 → IPv4 覆盖已写入的 IPv6 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidCrossPortV4Preferred)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "2001:db8::1");
    WriteFakeGidAt("gid_hca", 2, 0, "0000:0000:0000:0000:0000:ffff:0a00:0004"); /* v4-mapped → 10.0.0.4 */
    W(SingleNicPcieXml("gid_hca").c_str());

    /* 与端口遍历顺序无关：port2 先访问则已命中 IPv4 并 break；port1 先访问则被 port2 覆盖 */
    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.4");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 读目录下首个数字条目名：与生产 readdir 扫描顺序一致，避免用例依赖文件系统目录序 */
static std::string FirstNumericEntry(const char* dirPath)
{
    DIR* dir = opendir(dirPath);
    if (dir == NULL) {
        return std::string();
    }
    std::string first;
    for (struct dirent* ent = readdir(dir); ent != NULL; ent = readdir(dir)) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
            continue;
        }
        first = ent->d_name;
        break;
    }
    closedir(dir);
    return first;
}

/* 单端口多个可用 IPv6：取扫描顺序中的第一个，后续 IPv6 不得覆盖 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidFirstIpv6Wins)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "2001:db8::1");
    WriteFakeGidAt("gid_hca", 1, 1, "2001:db8::2");
    std::string firstIdx = FirstNumericEntry("/tmp/ut_hca/gid_hca/ports/1/gids");
    ASSERT_FALSE(firstIdx.empty());
    std::string expect = (firstIdx == "0") ? "2001:db8::1" : "2001:db8::2";
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, expect.c_str());
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* 双端口各一个可用 IPv6：取扫描顺序中的第一个端口，后续端口 IPv6 不得覆盖 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidCrossPortFirstIpv6Wins)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "2001:db8::1");
    WriteFakeGidAt("gid_hca", 2, 0, "2001:db8::2");
    std::string firstPort = FirstNumericEntry("/tmp/ut_hca/gid_hca/ports");
    ASSERT_FALSE(firstPort.empty());
    std::string expect = (firstPort == "1") ? "2001:db8::1" : "2001:db8::2";
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, expect.c_str());
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* down 端口残留的 GID 不参与择优：跳过非 ACTIVE 端口，取 ACTIVE 端口的地址 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipDownPort)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001"); /* port1 残留 10.0.0.1 */
    WriteFakePortState("gid_hca", 1, "1: DOWN");
    WriteFakeGidAt("gid_hca", 2, 0, "0000:0000:0000:0000:0000:ffff:0a00:0002"); /* port2 → 10.0.0.2 */
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.2");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 仅剩 down 端口：残留 GID 全部跳过，解析失败 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidDownPortOnly)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    WriteFakePortState("gid_hca", 1, "1: DOWN");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* ACTIVE_DEFER（5）不是 ACTIVE，同样跳过 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidActiveDeferSkipped)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    WriteFakePortState("gid_hca", 1, "5: ACTIVE_DEFER");
    WriteFakeGidAt("gid_hca", 2, 0, "0000:0000:0000:0000:0000:ffff:0a00:0002");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.2");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 端口 state 缺失按非 ACTIVE 处理（fail-closed） */
TEST_F(NpuNicAffinityTest, Nic_HcaGidPortStateMissing)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    unlink("/tmp/ut_hca/gid_hca/ports/1/state");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 仅 RoCE v2 类型参与择优：v1 类型 GID 被跳过 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipNonRoceV2)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    WriteFakeGidType("gid_hca", 1, 0, "RoCE v1");
    WriteFakeGidAt("gid_hca", 1, 1, "0000:0000:0000:0000:0000:ffff:0a00:0002");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.2");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 全部 GID 类型均非 RoCE v2 → 解析失败 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidOnlyRoceV1)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    WriteFakeGidType("gid_hca", 1, 0, "RoCE v1");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* GID 类型文件缺失按不可用处理（fail-closed） */
TEST_F(NpuNicAffinityTest, Nic_HcaGidTypeMissing)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    unlink("/tmp/ut_hca/gid_hca/ports/1/gid_attrs/types/0");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* v4-mapped 全零（::ffff:0.0.0.0）被过滤，不参与 IPv4 优先 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipV4MappedZero)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0000:0000"); /* ::ffff:0.0.0.0 */
    WriteFakeGidAt("gid_hca", 1, 1, "2001:db8::5");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::5");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* fe80::/10 内的链路本地（如 fe90::）同样被过滤 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipLinkLocalOutside64)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "fe90::1");
    WriteFakeGidAt("gid_hca", 1, 1, "2001:db8::6");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::6");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* device/net 网卡 down 时 GID 路径跳过（GID 表可能残留未清除的地址） */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipDownNetdev)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    TeardownFakeNet();
    FakeIfaddr downDev = {"eth0", 0, "10.0.0.1"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &downDev, 1);
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 网卡 IFF_UP 置位但 IFF_RUNNING 未置位（carrier down，如 bond 从口链路故障）：
   双位判定任一位缺失都应跳过 GID 路径，且回退路径同样不可用 → 解析失败 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidSkipNoRunningNetdev)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    TeardownFakeNet();
    /* 仅 IFF_UP、无 IFF_RUNNING；地址保留，确保失败原因是 flags 而非缺地址 */
    FakeIfaddr noRunningDev = {"eth0", IFF_UP, "10.0.0.1"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &noRunningDev, 1);
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 普通网卡：IFF flags 均 up，但 carrier=0 → 两项需同时满足，GID 路径跳过且无可分配地址 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidNormalNetdevLinkDown)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    WriteFakeSysfsAttr("eth0", "carrier", "0"); /* 覆盖 SetupFakeHca 的默认 carrier=1 */
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* ──────── 假 bond sysfs：NET_CLASS_PATH_TEMPLATE 已重定向到 /tmp/ut_sysfs/net ──────── */

/* 把 iface 配成 bond 从口：master 链接指向主口，并写主口 carrier/operstate */
static void SetupFakeBondSlave(const char* iface, const char* master, const char* carrier, const char* operstate)
{
    char dir[512];
    sprintf_s(dir, sizeof(dir), "/tmp/ut_sysfs/net/%s", iface);
    EnsureDir(dir);
    char linkPath[576];
    sprintf_s(linkPath, sizeof(linkPath), "%s/master", dir);
    (void)unlink(linkPath);
    char target[576];
    sprintf_s(target, sizeof(target), "../../devices/virtual/net/%s", master);
    ASSERT_EQ(symlink(target, linkPath), 0);
    WriteFakeSysfsAttr(master, "carrier", carrier);
    WriteFakeSysfsAttr(master, "operstate", operstate);
}

/* 把 iface 配成 bond 主口：bonding 子目录标记 + 自身 carrier/operstate */
static void SetupFakeBondMaster(const char* iface, const char* carrier, const char* operstate)
{
    char bondingDir[576];
    sprintf_s(bondingDir, sizeof(bondingDir), "/tmp/ut_sysfs/net/%s/bonding", iface);
    EnsureDir(bondingDir);
    WriteFakeSysfsAttr(iface, "carrier", carrier);
    WriteFakeSysfsAttr(iface, "operstate", operstate);
}

/* 写 bond 主口的成员口列表：/tmp/ut_sysfs/net/<bond>/bonding/slaves（空格/制表符分隔） */
static void WriteFakeBondSlaves(const char* bond, const char* slaves)
{
    char dir[576];
    sprintf_s(dir, sizeof(dir), "/tmp/ut_sysfs/net/%s/bonding", bond);
    EnsureDir(dir);
    char path[640];
    sprintf_s(path, sizeof(path), "%s/slaves", dir);
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    fprintf(fp, "%s\n", slaves);
    fclose(fp);
}

/* bond 从口自身 carrier down，但主口 up：GID 路径应可用（以主口状态为准） */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondSlaveMasterUp)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr slaveDown = {"eth0", 0, nullptr};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &slaveDown, 1);
    SetupFakeBondSlave("eth0", "bond_ut0", "1", "up");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.1");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* bond 从口自身 up 且有地址，但主口 down：GID 路径跳过，回退 device/net 自身地址 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondSlaveMasterDown)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr slaveUp = {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.9"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &slaveUp, 1);
    SetupFakeBondSlave("eth0", "bond_ut0", "0", "down");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.9");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* bond 主口：carrier/operstate 与 IFF_UP|IFF_RUNNING 均满足 → GID 路径可用 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondMasterSelfStateUp)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr masterUp = {"eth0", IFF_UP | IFF_RUNNING, nullptr};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &masterUp, 1);
    SetupFakeBondMaster("eth0", "1", "up");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.1");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* bond 主口：carrier/operstate 均 up，但 IFF flags down → 两项需同时满足，GID 路径跳过 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondMasterFlagsDown)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr masterDown = {"eth0", 0, nullptr};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &masterDown, 1);
    SetupFakeBondMaster("eth0", "1", "up");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* bond 主口：自身 ifaddrs up 且有地址，但 sysfs carrier=0 → GID 路径跳过，走回退 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondMasterCarrierDown)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr masterUp = {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.9"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &masterUp, 1);
    SetupFakeBondMaster("eth0", "0", "up");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.9");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* bond 主口：carrier=1 但 operstate 非 up → 同样判为不可用，走回退 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondMasterOperstateDown)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr masterUp = {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.9"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &masterUp, 1);
    SetupFakeBondMaster("eth0", "1", "down");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.9");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* master 路径存在但不是符号链接（readlink 返回 EINVAL）：无法确定是否从口，
   GID 路径跳过而不是按"非从口"回退到自身状态 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidBondLinkAbnormal)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    TeardownFakeNet();
    FakeIfaddr netUp = {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.9"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &netUp, 1);
    WriteFakeSysfsAttr("eth0", "master", "not_a_symlink");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.9");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* eth 名为 bond 主口：自身无 infiniband，通过 bonding/slaves 成员口反查到 HCA 并解析 IP */
TEST_F(NpuNicAffinityTest, Nic_BondMasterMemberMapsHca)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    WriteFakeBondSlaves("bond_ut0", "eth0");
    W(SingleNicPcieXml("bond_ut0").c_str());

    AssertRoceIpOk(0, "10.0.0.1");
}

/* bond 成员口按顺序尝试：无 infiniband 的成员跳过，继续下一个 */
TEST_F(NpuNicAffinityTest, Nic_BondMasterMemberSkipsNoHcaMember)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    WriteFakeBondSlaves("bond_ut0", "  eth1\teth0  ");
    W(SingleNicPcieXml("bond_ut0").c_str());

    AssertRoceIpOk(0, "10.0.0.1");
}

/* bond 主口没有 bonding/slaves 文件 → 退化为按 HCA 名处理，校验失败不分配 IP */
TEST_F(NpuNicAffinityTest, Nic_BondSlavesMissing_TreatedAsHca)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    W(SingleNicPcieXml("bond_ut0").c_str());

    AssertRoceIpFail(0);
}

/* bond 主口 bonding/slaves 为空 → 无成员可查，退化为按 HCA 名处理，校验失败不分配 IP */
TEST_F(NpuNicAffinityTest, Nic_BondSlavesEmpty_TreatedAsHca)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    WriteFakeBondSlaves("bond_ut0", "");
    W(SingleNicPcieXml("bond_ut0").c_str());

    AssertRoceIpFail(0);
}

/* bond 成员口有 infiniband，但 HCA 不可用 → 映射成功但校验失败，不分配 IP */
TEST_F(NpuNicAffinityTest, Nic_BondMemberHcaNotRegistered)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.1");
    SetupFakeNetdevHca("eth2", "ghost_hca");
    WriteFakeBondSlaves("bond_ut0", "eth2");
    W(SingleNicPcieXml("bond_ut0").c_str());

    AssertRoceIpFail(0);
}

/* device/net 缺失时 GID 路径跳过 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidNetdevMissing)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "0000:0000:0000:0000:0000:ffff:0a00:0001");
    system("rm -rf /tmp/ut_hca/gid_hca/device");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* GID 表无可用地址（全被过滤）→ 回退老路径 device/net/<eth> → getifaddrs */
TEST_F(NpuNicAffinityTest, Nic_HcaFallbackToNetDev)
{
    SetUpSingleNpuNic(3); /* 单 NPU + 清空假网卡链 */
    TeardownFakeHca();
    SetupFakeHca("gid_hca", "eth0");            /* 仅建 GID 目录 */
    SetupFakeNet("eth0", "10.0.0.9");           /* eth0 有地址，同时 sync 会写 gid0 */
    ClearFakeGids("gid_hca");                   /* 清掉自动生成的 GID */
    WriteFakeGidAt("gid_hca", 1, 0, "::1");     /* 仅环回 */
    WriteFakeGidAt("gid_hca", 1, 1, "fe80::1"); /* 仅链路本地 */
    SetupFakeNetDev("gid_hca", "eth0");         /* 老路径入口 device/net/eth0 */
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.9");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* ports 目录缺失（GID 路径整体不可用）→ 直接回退老路径 */
TEST_F(NpuNicAffinityTest, Nic_HcaFallbackNoGidDir)
{
    SetUpSingleNpuNic(3);
    TeardownFakeHca();
    RegisterFakeHca("gid_hca");
    SetupFakeNet("eth0", "10.0.0.8");   /* 假网卡 eth0 有地址 */
    SetupFakeNetDev("gid_hca", "eth0"); /* 无 ports 目录，仅 device/net */
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.8");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 两条路径都有可用地址时，GID 路径优先于 device/net 回退 */
TEST_F(NpuNicAffinityTest, Nic_HcaGidPriorityOverNetDev)
{
    SetUpSingleNpuNic(3);
    TeardownFakeHca();
    SetupFakeHca("gid_hca", "eth0");
    SetupFakeNet("eth0", "10.0.0.9");               /* 回退路径可用：eth0 → 10.0.0.9 */
    WriteFakeGidAt("gid_hca", 1, 0, "2001:db8::9"); /* GID 路径也可用，应优先取它 */
    SetupFakeNetDev("gid_hca", "eth0");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::9");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* NIC 故障：GID 无可用项，且回退路径 device/net 目录为空 → 解析失败 */
TEST_F(NpuNicAffinityTest, Nic_HcaNetDevEmptyDir)
{
    SetUpSingleNpuNic(3);
    TeardownFakeHca();
    SetupFakeHca("gid_hca", "eth0");        /* 建 GID 目录；假网卡链已清空，不会自动生成 GID */
    WriteFakeGidAt("gid_hca", 1, 0, "::1"); /* 仅环回 → GID 路径失败 */
    /* 回退目录存在但为空 */
    system("rm -rf /tmp/ut_hca/gid_hca/device/net && mkdir -p /tmp/ut_hca/gid_hca/device/net");
    W(SingleNicPcieXml("gid_hca").c_str());

    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* NIC 故障：eth 名不在 getifaddrs 返回列表中 */
TEST_F(NpuNicAffinityTest, Nic_EthNotInIfaddrs)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    /* XML 中 name 直接是 eth 名，但 getifaddrs 只返回 lo，没有 eth0 */
    TeardownFakeNet();
    {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa->ifa_next = NULL;
        ifa->ifa_name = strdup("lo");
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in* sin = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
        sin->sin_family = AF_INET;
        inet_pton(AF_INET, "127.0.0.1", &sin->sin_addr);
        ifa->ifa_addr = (struct sockaddr*)sin;
        g_fakeIfaddr = ifa;
    }
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* eth 名无 netdev 地址：应使用反查到的 HCA 读取 GID 表，而不是用原始 eth 名查 HCA 路径 */
TEST_F(NpuNicAffinityTest, Nic_EthNoAddrUsesMappedHcaGid)
{
    SetUpGidOnlyHca("gid_hca"); /* eth0 无地址、flags up、carrier/operstate up */
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.66");
    W(SingleNicPcieXml("eth0").c_str()); /* XML 中直接写 eth 名 */

    AssertRoceIpOk(0, "10.0.0.66");
}

/* eth 名有 netdev 地址时优先取自身地址，即使映射 HCA 的 GID 另有地址 */
TEST_F(NpuNicAffinityTest, Nic_EthAddrPreferredOverGid)
{
    SetUpGidOnlyHca("gid_hca");
    WriteFakeGidAt("gid_hca", 1, 0, "10.0.0.66");
    TeardownFakeNet();
    FakeIfaddr eth0Addr = {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.9"};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, &eth0Addr, 1);
    W(SingleNicPcieXml("eth0").c_str());

    AssertRoceIpOk(0, "10.0.0.9");
}

/* NIC 故障：eth 存在但 ifa_addr 为 NULL */
TEST_F(NpuNicAffinityTest, Nic_EthIfaAddrNull)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    TeardownFakeNet();
    {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa->ifa_next = NULL;
        ifa->ifa_name = strdup("eth0");
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        ifa->ifa_addr = NULL; /* 地址为空 */
        g_fakeIfaddr = ifa;
    }
    ClearFakeGids("hrn5_0"); /* 清空 GID，聚焦 eth 地址解析失败 */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* eth 只有 IPv6 地址时回退到 IPv6（IPv4 优先，无 IPv4 用第一个 IPv6） */
TEST_F(NpuNicAffinityTest, Nic_EthOnlyIpv6)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    TeardownFakeNet();
    {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa->ifa_next = NULL;
        ifa->ifa_name = strdup("eth0");
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in6* sin6 = (struct sockaddr_in6*)calloc(1, sizeof(struct sockaddr_in6));
        sin6->sin6_family = AF_INET6;
        inet_pton(AF_INET6, "2001:db8::1", &sin6->sin6_addr);
        ifa->ifa_addr = (struct sockaddr*)sin6;
        g_fakeIfaddr = ifa;
    }
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::1");
}

/* eth 只有链路本地 IPv6（fe80::）时视为不可用 */
TEST_F(NpuNicAffinityTest, Nic_EthOnlyLinkLocalIpv6)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    TeardownFakeNet();
    {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa->ifa_next = NULL;
        ifa->ifa_name = strdup("eth0");
        ifa->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in6* sin6 = (struct sockaddr_in6*)calloc(1, sizeof(struct sockaddr_in6));
        sin6->sin6_family = AF_INET6;
        inet_pton(AF_INET6, "fe80::1", &sin6->sin6_addr);
        ifa->ifa_addr = (struct sockaddr*)sin6;
        g_fakeIfaddr = ifa;
    }
    ClearFakeGids("hrn5_0"); /* 清空 GID，聚焦链路本地地址过滤 */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 同网卡同时有 IPv4 和 IPv6：优先 IPv4（即使 IPv6 排在链前） */
TEST_F(NpuNicAffinityTest, Nic_EthMixedIpv4Ipv6)
{
    SetUpSingleNpuNic(3);
    /* 先列 IPv4 再列 IPv6 → 头插后链序 IPv6 在前、IPv4 在后，验证仍优先 IPv4 */
    FakeIfaddr list[] = {
        {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.1"},
        {"eth0", IFF_UP | IFF_RUNNING, "2001:db8::1"},
    };
    BuildFakeIfaddrsChain(&g_fakeIfaddr, list, 2);

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "10.0.0.1");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV4);
}

/* 同网卡有多条 IPv6：取遍历顺序第一个非链路本地 */
TEST_F(NpuNicAffinityTest, Nic_EthMultipleIpv6)
{
    SetUpSingleNpuNic(3);
    /* 先列 ::2 再列 ::1 → 头插后链序 ::1 在前，应取它 */
    FakeIfaddr list[] = {
        {"eth0", IFF_UP | IFF_RUNNING, "2001:db8::2"},
        {"eth0", IFF_UP | IFF_RUNNING, "2001:db8::1"},
    };
    BuildFakeIfaddrsChain(&g_fakeIfaddr, list, 2);

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, "2001:db8::1");
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);
}

/* 边界：最长展开 IPv6（39 字符，inet_ntop 实际最长文本）经完整链路不截断 */
TEST_F(NpuNicAffinityTest, Boundary_AddrMaxIpv6)
{
    SetUpSingleNpuNic(3);
    const char* maxIpv6 = "2001:db8:85a3:1234:5678:9abc:def0:7334";
    FakeIfaddr list[] = {{"eth0", IFF_UP | IFF_RUNNING, maxIpv6}};
    BuildFakeIfaddrsChain(&g_fakeIfaddr, list, 1);

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
    EXPECT_STREQ(ip.addr, maxIpv6);
    EXPECT_EQ(ip.type, NPU_NIC_ADDR_TYPE_IPV6);

    Addr addr;
    AddrInit(&addr);
    AddrSetIP(&addr, ip.addr, ip.type);
    EXPECT_STREQ(addr.addr, maxIpv6);
    EXPECT_STREQ(addr.addr_type, "IPV6");
}

/* 边界：EID 全 0xff → 32 字符十六进制 + addr_type EID */
TEST_F(NpuNicAffinityTest, Boundary_AddrEidFull)
{
    Addr addr;
    AddrInit(&addr);
    dcmi_urma_eid_t eid;
    memset(&eid, 0xff, sizeof(eid));
    AddrSetEID(&addr, &eid);
    EXPECT_STREQ(addr.addr_type, "EID");
    EXPECT_EQ(strlen(addr.addr), 32U);
    for (int i = 0; i < 32; i++) {
        EXPECT_EQ(addr.addr[i], 'f');
    }
}

/* AddrSetIP 传入 UNKNOWN 应被拒（fail-fast），不写 addr/addr_type */
TEST_F(NpuNicAffinityTest, AddrSetIP_UnknownRejected)
{
    Addr addr;
    AddrInit(&addr);
    AddrSetIP(&addr, "2001:db8::1", NPU_NIC_ADDR_TYPE_UNKNOWN);
    EXPECT_STREQ(addr.addr, "");
    EXPECT_STREQ(addr.addr_type, "");
}

/* 组内部分 NIC 故障：第一张 NIC 不可达，自动 fallback 到同组第二张 */
TEST_F(NpuNicAffinityTest, Nic_FallbackWhenFirstDown)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    /* 只创建 hrn5_1 的 HCA，不创建 hrn5_0 → hrn5_0 不可达，fallback 到 hrn5_1 */
    SetupFakeHca("hrn5_1", "eth1");
    SetupFakeNet("eth1", "10.0.0.2");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<nic>\n<net name=\"hrn5_1\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), 0);
    ASSERT_STREQ(ip.addr, "10.0.0.2");
}

/* NIC down：eth0 存在但网卡 down（无 IFF_UP），应跳过并回退到同组 hrn5_1/eth1 */
TEST_F(NpuNicAffinityTest, Nic_EthDownFallback)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;

    /* 手动构造 ifaddrs：eth0 网卡 down（无 IFF_UP），eth1 正常 up */
    TeardownFakeNet();
    struct ifaddrs* head = NULL;
    {
        struct ifaddrs* ifa0 = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa0->ifa_next = head;
        ifa0->ifa_name = strdup("eth0");
        ifa0->ifa_flags = 0; /* down */
        struct sockaddr_in* sin0 = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
        sin0->sin_family = AF_INET;
        inet_pton(AF_INET, "10.0.0.1", &sin0->sin_addr);
        ifa0->ifa_addr = (struct sockaddr*)sin0;
        head = ifa0;
    }
    {
        struct ifaddrs* ifa1 = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ifa1->ifa_next = head;
        ifa1->ifa_name = strdup("eth1");
        ifa1->ifa_flags = IFF_UP | IFF_RUNNING;
        struct sockaddr_in* sin1 = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
        sin1->sin_family = AF_INET;
        inet_pton(AF_INET, "10.0.0.2", &sin1->sin_addr);
        ifa1->ifa_addr = (struct sockaddr*)sin1;
        head = ifa1;
    }
    g_fakeIfaddr = head;

    /* hrn5_0→eth0 由 SetUp 已建，此处补建 hrn5_1→eth1 */
    SetupFakeHca("hrn5_1", "eth1");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<nic>\n<net name=\"hrn5_1\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), 0);
    EXPECT_STREQ(ip.addr, "10.0.0.2");
}

/* IFF_UP 置位但 IFF_RUNNING 未置位（link down）→ 跳过并回退到同组可用网卡 */
TEST_F(NpuNicAffinityTest, Nic_EthUpNoRunningFallback)
{
    SetUpSingleNpuNic(3);
    FakeIfaddr list[] = {
        {"eth0", IFF_UP, "10.0.0.1"},               /* link down：有 IFF_UP 但无 IFF_RUNNING */
        {"eth1", IFF_UP | IFF_RUNNING, "10.0.0.2"}, /* 正常 up */
    };
    BuildFakeIfaddrsChain(&g_fakeIfaddr, list, 2);

    /* hrn5_0→eth0 由 SetUp 已建，此处补建 hrn5_1→eth1 */
    SetupFakeHca("hrn5_1", "eth1");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<nic>\n<net name=\"hrn5_1\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), 0);
    EXPECT_STREQ(ip.addr, "10.0.0.2");
}

/* NPU 故障：BDF 不匹配 → XML 中的 busid 与所有 NPU 的 BDF 都不一致 */
TEST_F(NpuNicAffinityTest, Npu_BdfNoMatch)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    /* XML 引用 busid=0000:ff:00.0，而 NPU0 的 BDF 是 0000:03:00.0 → 不匹配 */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:ff:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* NPU 故障：hal_get_device_pcie_info 全失败 → BDF 表全空 → 无匹配 */
TEST_F(NpuNicAffinityTest, Npu_PcieInfoAllFail)
{
    S(1, 0); /* pcie=0 → 不 mock hal_get_device_pcie_info */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* NPU 去重：UB 格式中同组重复 chipphyid → 不影响分配 */
TEST_F(NpuNicAffinityTest, Npu_DupPhyId_UB)
{
    S(2, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n"
      "<npu chipphyid=\"0\"/>\n"
      "</ub>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), 0);
    ASSERT_STREQ(ip.addr, "10.0.0.1");
}

/* NPU 去重：PCIE 格式中同组重复 BDF → 不影响分配 */
TEST_F(NpuNicAffinityTest, Npu_DupBdf_PCIE)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), 0);
    ASSERT_STREQ(ip.addr, "10.0.0.1");
}

/* 所有 NIC 不可达 → 返回 -1 */
TEST_F(NpuNicAffinityTest, Error_AllNicsUnreachable)
{
    TeardownFakeHca();
    TeardownFakeNet();
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* 组内无 NPU：只有 NIC 没有 NPU → 返回 -1 */
TEST_F(NpuNicAffinityTest, Error_GroupWithoutNpu)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:00:01.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "</pci>\n</cpu>\n</system>\n");
    NpuNicIp ip = {0};
    ASSERT_NE(GetRoceIpFromXml(0, &ip), TOPO_SUCCESS);
}

/* GetTopoFilePathFromFile：正常路径，合法 JSON 应正确提取 topo_file_path 值 */
TEST_F(NpuNicAffinityTest, GetTopoFilePathFromFile_Success)
{
    const char* path = "/tmp/ut_topo_file_success.json";
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    const char* content
        = "{\n  \"version\": \"2.0\",\n  \"topo_file_path\": \"/usr/local/ascend/driver/topo/950/atlas_950_1.json\"\n}";
    ASSERT_GT(fprintf(fp, "%s", content), 0);
    fclose(fp);

    char buf[256] = {0};
    int ret = GetTopoFilePathFromFile(path, buf, sizeof(buf));
    EXPECT_EQ(ret, 0);
    EXPECT_STREQ(buf, "/usr/local/ascend/driver/topo/950/atlas_950_1.json");
    unlink(path);
}

/* GetTopoFilePathFromFile：文件不存在应返回 -1 */
TEST_F(NpuNicAffinityTest, GetTopoFilePathFromFile_FileNotFound)
{
    char buf[64] = {0};
    EXPECT_EQ(GetTopoFilePathFromFile("/tmp/ut_topo_file_not_exist.json", buf, sizeof(buf)), -1);
}

/* GetTopoFilePathFromFile：JSON 中无 topo_file_path 字段应返回 -1 */
TEST_F(NpuNicAffinityTest, GetTopoFilePathFromFile_NoField)
{
    const char* path = "/tmp/ut_topo_file_nofield.json";
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    ASSERT_GT(fprintf(fp, "%s", "{\n  \"version\": \"2.0\"\n}"), 0);
    fclose(fp);

    char buf[64] = {0};
    EXPECT_EQ(GetTopoFilePathFromFile(path, buf, sizeof(buf)), -1);
    unlink(path);
}

/* GetTopoFilePathFromFile：strncpy_s 失败（如缓冲区不足）应提前返回 -1，不越界写 */
TEST_F(NpuNicAffinityTest, GetTopoFilePathFromFile_StrncpyFailed)
{
    const char* path = "/tmp/ut_topo_file_strncpy_fail.json";
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    const char* content
        = "{\n  \"version\": \"2.0\",\n  \"topo_file_path\": \"/usr/local/ascend/driver/topo/950/atlas_950_1.json\"\n}";
    ASSERT_GT(fprintf(fp, "%s", content), 0);
    fclose(fp);

    /* 默认 llt_stub_sec.c 的 strncpy_s stub 恒返 0，此处强制注入失败返回值 */
    MOCKER(strncpy_s).stubs().will(returnValue(1));

    char buf[256] = {0};
    EXPECT_EQ(GetTopoFilePathFromFile(path, buf, sizeof(buf)), -1);
    unlink(path);
}

/* ParseXmlTags：标签数超过 maxTags 时超限标签被丢弃，解析仍成功且 tagCount == maxTags */
TEST_F(NpuNicAffinityTest, ParseXmlTags_TagsExceedMax_DroppedCounted)
{
    const char* path = "/tmp/ut_xml_overflow.xml";
    FILE* fp = fopen(path, "w");
    ASSERT_NE(fp, nullptr);
    /* 构造 5 个 <pci> 标签，maxTags 传入 2 */
    fputs("<system version=\"1.0\">\n<cpu numaid=\"0\">\n", fp);
    fputs("<pci busid=\"0000:01:00.0\"/>\n", fp);
    fputs("<pci busid=\"0000:02:00.0\"/>\n", fp);
    fputs("<pci busid=\"0000:03:00.0\"/>\n", fp);
    fputs("<pci busid=\"0000:04:00.0\"/>\n", fp);
    fputs("<pci busid=\"0000:05:00.0\"/>\n", fp);
    fputs("</cpu>\n</system>\n", fp);
    fclose(fp);

    TagEntry tags[2] = {{{0}}};
    unsigned int tagCount = 0;
    TopoAddrResult ret = ParseXmlTags(path, tags, &tagCount, 2);
    EXPECT_EQ(ret, TOPO_SUCCESS); /* 超限丢弃不视为解析失败 */
    EXPECT_EQ(tagCount, 2U);      /* 写入数应被截断为 maxTags */
    unlink(path);
}

/* ══════════════════════════════════════════════════════════════
 *  无 XML 回退：驱动拓扑接口构建亲和矩阵
 * ══════════════════════════════════════════════════════════════ */

/* 构建多 NIC 假网卡链（头插，链序与入参相反），每个 NIC 一个 IPv4；
   nicNames[i]/ips[i] 传 NULL 时对应字段留空（模拟异常节点，如空名/无地址）；
   flags 传 NULL 时默认 IFF_UP | IFF_RUNNING，可指定每节点 flags（如未 UP、IFF_POINTOPOINT） */
static void BuildFakeNetChain(
    struct ifaddrs** outHead, const char* const nicNames[], const char* const ips[], int n,
    const unsigned int* flags = NULL)
{
    TeardownFakeNet(); /* 先回收旧链，避免覆盖 g_fakeIfaddr 时泄漏 */
    struct ifaddrs* head = NULL;
    for (int i = 0; i < n; i++) {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ASSERT_NE(ifa, nullptr);
        ifa->ifa_next = head;
        if (nicNames[i] != NULL) {
            ifa->ifa_name = strdup(nicNames[i]);
            ASSERT_NE(ifa->ifa_name, nullptr);
        }
        ifa->ifa_flags = (flags != NULL) ? flags[i] : IFF_UP | IFF_RUNNING;
        if (ips[i] != NULL) {
            struct sockaddr_in* sin = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
            ASSERT_NE(sin, nullptr);
            sin->sin_family = AF_INET;
            inet_pton(AF_INET, ips[i], &sin->sin_addr);
            ifa->ifa_addr = (struct sockaddr*)sin;
        }
        head = ifa;
    }
    *outHead = head;
    SyncFakeGidsFromNet();
}

/* 多 NPU 多 HCA 全正常：驱动全量查询，轮询把各列 IP 分给不同 NPU */
TEST_F(NpuNicAffinityTest, Fallback_MultiNpuMultiNic)
{
    S(4, 0);
    TeardownFakeHca();
    SetupFakeHca("hca0", "eth0");
    SetupFakeHca("hca1", "eth1");
    SetupFakeHca("hca2", "eth2");
    const char* eths[] = {"eth0", "eth1", "eth2"};
    const char* ips[] = {"10.0.0.1", "10.0.0.2", "10.0.0.3"};
    BuildFakeNetChain(&g_fakeIfaddr, eths, ips, 3);

    /* 全连接亲和：每个 NPU 与每个 HCA 均亲和 */
    for (int phyId = 0; phyId < 4; phyId++) {
        Affine(phyId, "hca0");
        Affine(phyId, "hca1");
        Affine(phyId, "hca2");
    }

    /* 枚举序即矩阵列序（生产不排序），3 列 IP 轮询分给 4 个 NPU：
       4 个 NPU 拿到的 IP 集合必为全部 3 个列 IP（第 4 个回绕重复） */
    std::set<std::string> got;
    for (unsigned int i = 0; i < 4; i++) {
        NpuNicIp ip = {0};
        ASSERT_EQ(GetRoceIpFromXml(i, &ip), 0);
        got.insert(ip.addr);
    }
    EXPECT_EQ(got, (std::set<std::string>{"10.0.0.1", "10.0.0.2", "10.0.0.3"}));
    EXPECT_EQ(g_driverCallCount, 48); /* 4 次调用 × 4 NPU × 3 HCA */
}

/* XML 文件不存在 → 回退驱动接口 */
TEST_F(NpuNicAffinityTest, Fallback_NoXml_Basic)
{
    S(1, 0);
    Affine(0, "hrn5_0"); /* SetUp 已为 hrn5_0 写好 GID（::ffff:10.0.0.1）→ 10.0.0.1 */
    AssertRoceIpOk(0, "10.0.0.1");
}

/* XML 双路径：主路径不存在、备用路径有效 → 使用 etc 兜底文件 */
TEST_F(NpuNicAffinityTest, XmlPath_PrimaryMissing_EtcUsed)
{
    S(1, 0);
    WEtc("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
         "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
         "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* XML 双路径：主路径为空文件（解析失败）→ 继续尝试备用路径 */
TEST_F(NpuNicAffinityTest, XmlPath_PrimaryParseFail_EtcUsed)
{
    S(1, 0);
    W("");
    WEtc("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
         "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
         "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* strcpy_s 拷贝 fail_tag 标签名时返回失败：用于构造"主路径解析中途失败、tags 残留部分标签"的场景 */
extern "C" int mock_strcpy_s_fail_tag(char* dest, size_t destMax, const char* src)
{
    (void)destMax;
    if (strcmp(src, "fail_tag") == 0) {
        return -1;
    }
    strcpy(dest, src);
    return 0;
}

/* XML 双路径：主路径解析中途失败（tags 已残留部分标签）→ etc 路径重新解析不受影响 */
TEST_F(NpuNicAffinityTest, XmlPath_PrimaryPartialResidue_EtcUsed)
{
    S(1, 0);
    /* 主路径第 1 个标签 <system> 已写入 tags[0]，第 2 个标签名 fail_tag 拷贝失败 → 解析返回错误 */
    W("<system version=\"1.0\">\n<fail_tag/>\n</system>\n");
    WEtc("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
         "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
         "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    MOCKER(strcpy_s).stubs().will(mockcpp::invoke(mock_strcpy_s_fail_tag));
    AssertRoceIpOk(0, "10.0.0.1");
}

/* XML 双路径：主路径有效时优先使用，备用路径即使有效也被忽略 */
TEST_F(NpuNicAffinityTest, XmlPath_PrimaryPriorityOverEtc)
{
    S(1, 0);
    SetupFakeHca("hrn5_1", "eth1");
    FakeIfaddr nets[] = {
        {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.1"},
        {"eth1", IFF_UP | IFF_RUNNING, "10.0.0.2"},
    };
    TeardownFakeNet();
    BuildFakeIfaddrsChain(&g_fakeIfaddr, nets, 2);
    SyncFakeGidsFromNet();

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    WEtc("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
         "<ub>\n<nic>\n<net name=\"hrn5_1\"/>\n</nic>\n"
         "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* XML 双路径：主路径与备用路径均不可用 → 回退驱动接口 */
TEST_F(NpuNicAffinityTest, XmlPath_BothUnavailable_FallbackDriver)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    W("");
    WEtc("");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 主路径能解析但无 NIC 定义：不尝试 etc，直接回退驱动接口 */
TEST_F(NpuNicAffinityTest, XmlPath_PrimaryNoNic_EtcNotUsed)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    SetupFakeHca("hrn5_1", "eth1");
    FakeIfaddr nets[] = {
        {"eth0", IFF_UP | IFF_RUNNING, "10.0.0.1"},
        {"eth1", IFF_UP | IFF_RUNNING, "10.0.0.2"},
    };
    TeardownFakeNet();
    BuildFakeIfaddrsChain(&g_fakeIfaddr, nets, 2);
    SyncFakeGidsFromNet();

    /* 主路径可解析、但没有 <net>；etc 里有 NIC 配置，若被读取结果会是 10.0.0.2 */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</cpu>\n</system>\n");
    WEtc("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
         "<ub>\n<nic>\n<net name=\"hrn5_1\"/>\n</nic>\n"
         "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* ─── 网卡名→HCA 名过滤：eth 名与 HCA 名都必须通过 HCA 可用性校验 ─── */

/* eth 名映射到可用 HCA → 正常解析 IP */
TEST_F(NpuNicAffinityTest, NicFilter_EthMappedHcaUsable)
{
    S(1, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* eth 名无 infiniband 子目录（无关联 RDMA 设备）→ 过滤，不分配 IP */
TEST_F(NpuNicAffinityTest, NicFilter_EthNoInfinibandDir)
{
    S(1, 0);
    system("rm -rf /tmp/ut_sysfs/net/eth0/device/infiniband");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* eth 名反查到的 HCA 不在 libibverbs 设备列表 → 过滤 */
TEST_F(NpuNicAffinityTest, NicFilter_EthHcaNotRegistered)
{
    S(1, 0);
    system("rm -rf /tmp/ut_sysfs/net/eth0/device/infiniband");
    SetupFakeNetdevHca("eth0", "ghost_hca");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* eth 名反查到的 HCA 打不开 → 过滤；eth 自身有地址也不分配 */
TEST_F(NpuNicAffinityTest, NicFilter_EthHcaOpenFail)
{
    S(1, 0);
    g_ibvOpenFailNames = {"hrn5_0"};
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* HCA 名不在 libibverbs 设备列表（仅 sysfs 可解析）→ 过滤 */
TEST_F(NpuNicAffinityTest, NicFilter_HcaNotRegistered)
{
    S(1, 0);
    SetupFakeNetDev("ghost_hca", "eth0");
    WriteFakeGidAt("ghost_hca", 1, 0, "10.0.0.66"); /* sysfs 可解析，但未注册到 libibverbs */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"ghost_hca\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* HCA 名在设备列表但打不开 → 过滤 */
TEST_F(NpuNicAffinityTest, NicFilter_HcaOpenFail)
{
    S(1, 0);
    g_ibvOpenFailNames = {"hrn5_0"};
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* 同一组内混合可用与不可用 NIC：不可用的被过滤，可用 NIC 正常分配 */
TEST_F(NpuNicAffinityTest, NicFilter_MixedUsableAndFiltered)
{
    S(1, 0);
    SetupFakeNetDev("ghost_hca", "eth0");
    WriteFakeGidAt("ghost_hca", 1, 0, "10.0.0.66");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"ghost_hca\"/>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 空网卡名 → 过滤，不分配 IP */
TEST_F(NpuNicAffinityTest, NicFilter_EmptyNicName)
{
    S(1, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* libibverbs 不可用 → HCA 过滤失败，不生成 L3 */
TEST_F(NpuNicAffinityTest, NicFilter_NoIbvLibrary_NoL3)
{
    S(1, 0);
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    g_ibvAvailable = false;
    reinit_ibv_ops();

    NpuNicIp ip = {0};
    EXPECT_EQ(GetRoceIpFromXml(0, &ip), TOPO_ERR_NOT_FOUND);

    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_NE(ProcessLayerRoce(0, &layer), TOPO_SUCCESS);
    EXPECT_EQ(layer.addr_count, 0);
}

/* eth 名被过滤后 ProcessLayerRoce 不生成 L3 */
TEST_F(NpuNicAffinityTest, NicFilter_EthFiltered_NoL3)
{
    S(1, 0);
    system("rm -rf /tmp/ut_sysfs/net/eth0/device/infiniband");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<ub>\n<nic>\n<net name=\"eth0\"/>\n</nic>\n"
      "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");

    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_NE(ProcessLayerRoce(0, &layer), TOPO_SUCCESS);
    EXPECT_EQ(layer.addr_count, 0);
}

/* XML 备用路径同样执行网卡过滤 */
TEST_F(NpuNicAffinityTest, NicFilter_EtcXmlEthFiltered)
{
    S(1, 0);
    system("rm -rf /tmp/ut_sysfs/net/eth0/device/infiniband");
    WEtc("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
         "<ub>\n<nic>\n<net name=\"eth0\"/>\n</nic>\n"
         "<npu chipphyid=\"0\"/>\n</ub>\n</cpu>\n</system>\n");
    AssertRoceIpFail(0);
}

/* HCA 枚举全部来自 libibverbs：设备列表里的每个名字各查询一次 */
TEST_F(NpuNicAffinityTest, Fallback_VerbsEnumeration)
{
    S(1, 0);
    /* hrn5_0 有假 GID 表可解出 IP；verbs_only 只用于确认枚举来源是 verbs */
    g_ibvDevNames = {"hrn5_0", "verbs_only"};
    Affine(0, "hrn5_0");
    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 2); /* 由 verbs 枚举出的 2 个 HCA 各查询一次 */
}

/* libibverbs 没有可用设备 → 回退构建失败 */
TEST_F(NpuNicAffinityTest, Fallback_VerbsEmptyList)
{
    S(1, 0);
    TeardownFakeHca(); /* 设备列表清空 */
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0, TOPO_ERR_NOT_FOUND);
    EXPECT_EQ(g_driverCallCount, 0);
}

/* ibv_get_device_list 返回 NULL → 回退构建失败 */
TEST_F(NpuNicAffinityTest, Fallback_IbvDeviceListFail)
{
    S(1, 0);
    g_ibvListFail = true;
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0, TOPO_ERR_SYSCALL);
    EXPECT_EQ(g_driverCallCount, 0);
}

/* 枚举阶段不再剔除打不开的 HCA：bad_hca 仍参与驱动查询，仅在 IP 解析阶段被过滤 */
TEST_F(NpuNicAffinityTest, Fallback_VerbsOpenFailSkip)
{
    S(1, 0);
    g_ibvDevNames = {"hrn5_0", "bad_hca"};
    g_ibvOpenFailNames = {"bad_hca"};
    Affine(0, "hrn5_0");
    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 2); /* hrn5_0 与 bad_hca 都参与驱动查询 */
}

/* 全部 HCA 都打不开 → 枚举仍成功，但 IP 解析阶段全部被过滤，无 IP 可用 */
TEST_F(NpuNicAffinityTest, Fallback_VerbsAllOpenFail)
{
    S(1, 0);
    g_ibvOpenFailNames = {"hrn5_0"};
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0, TOPO_ERR_NOT_FOUND);
    EXPECT_EQ(g_driverCallCount, 1);
}

/* 入参为空 → 直接返回错误，不触发库加载 */
TEST_F(NpuNicAffinityTest, Error_GetIbvOpsNullArgument)
{
    reinit_ibv_ops();
    g_ibvDlopenCount = 0;
    EXPECT_EQ(hal_get_ibv_ops(NULL), -1);
    EXPECT_EQ(g_ibvDlopenCount, 0);
}

/* 1825 核心场景：libibverbs 缺失（未安装驱动链接）→ 加载失败且不生成 L3；
   失败态缓存后不再重复 dlopen；恢复可用态后可正常生成 L3 */
TEST_F(NpuNicAffinityTest, Fallback_IbvLibraryMissingThenAvailable)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    g_ibvAvailable = false;
    reinit_ibv_ops();
    g_ibvDlopenCount = 0;

    /* ① 库缺失：加载失败，L3 层不生成 */
    NpuNicIp ip = {0};
    EXPECT_EQ(GetRoceIpFromXml(0, &ip), TOPO_ERR_SYSCALL);
    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_NE(ProcessLayerRoce(0, &layer), TOPO_SUCCESS);
    EXPECT_EQ(layer.addr_count, 0);

    /* ② 失败态已缓存：再次调用不再尝试 dlopen */
    int dlopenCount = g_ibvDlopenCount;
    EXPECT_NE(ProcessLayerRoce(0, &layer), TOPO_SUCCESS);
    EXPECT_EQ(g_ibvDlopenCount, dlopenCount);

    /* ③ 恢复可用态：复位加载缓存后可正常枚举并生成 L3 */
    g_ibvAvailable = true;
    reinit_ibv_ops();
    EXPECT_EQ(ProcessLayerRoce(0, &layer), 0);
    EXPECT_EQ(layer.net_layer, 3);
    EXPECT_EQ(layer.addr_count, 1);
    EXPECT_STREQ(layer.rank_addr_list[0].addr, "10.0.0.1");
}

/* 现实常见发行版形态：只装运行库 libibverbs.so.1、无 libibverbs.so 符号链接 →
   回退命中，L3 正常生成；计数为 2 同时锁死"首选库→回退库"的尝试顺序与库名拼写
   （顺序颠倒或回退库名写错时，首次即成功或两次都失败，计数不为 2） */
TEST_F(NpuNicAffinityTest, Fallback_IbvUnversionedLibraryMissing)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    g_ibvUnversionedFail = true;
    reinit_ibv_ops();
    g_ibvDlopenCount = 0;

    NetLayer layer;
    memset_s(&layer, sizeof(layer), 0, sizeof(layer));
    EXPECT_EQ(ProcessLayerRoce(0, &layer), 0);
    EXPECT_EQ(layer.net_layer, 3);
    EXPECT_EQ(layer.addr_count, 1);
    EXPECT_STREQ(layer.rank_addr_list[0].addr, "10.0.0.1");
    EXPECT_EQ(g_ibvDlopenCount, 2); /* 先试 libibverbs.so 失败，回退 libibverbs.so.1 成功 */

    /* 加载成功后进入缓存：不再重复 dlopen */
    int dlopenCount = g_ibvDlopenCount;
    EXPECT_EQ(ProcessLayerRoce(0, &layer), 0);
    EXPECT_EQ(g_ibvDlopenCount, dlopenCount);
}

/* libibverbs 存在但缺少必需符号 → 加载失败并释放句柄，失败态缓存 */
TEST_F(NpuNicAffinityTest, Fallback_IbvSymbolMissing)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    g_ibvMissingSymbol = true;
    reinit_ibv_ops();
    g_ibvDlopenCount = 0;
    g_ibvDlcloseCount = 0;

    AssertRoceIpFail(0, TOPO_ERR_SYSCALL);
    EXPECT_EQ(g_ibvDlcloseCount, 1); /* 失败分支关闭句柄，避免引用计数泄漏 */

    int dlopenCount = g_ibvDlopenCount;
    AssertRoceIpFail(0, TOPO_ERR_SYSCALL);
    EXPECT_EQ(g_ibvDlopenCount, dlopenCount); /* 失败态缓存：不再重复加载 */
    EXPECT_EQ(g_ibvDlcloseCount, 1);
}

/* XML 能解析但其中无 NIC 定义 → 同样回退驱动接口 */
TEST_F(NpuNicAffinityTest, Fallback_XmlNoNic)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<pci busid=\"0000:03:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 空 XML 文件 → 回退驱动接口 */
TEST_F(NpuNicAffinityTest, Fallback_EmptyFile)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    W("");
    AssertRoceIpOk(0, "10.0.0.1");
}

/* 轮询按枚举列序分发：2 列 HCA 分给 4 个 NPU，必然回绕（偶数 NPU 同列、奇数 NPU 同列） */
TEST_F(NpuNicAffinityTest, Fallback_RoundRobinWrapAround)
{
    S(4, 0);
    TeardownFakeHca();
    SetupFakeHca("hca0", "eth0");
    SetupFakeHca("hca1", "eth1");
    const char* eths[] = {"eth0", "eth1"};
    const char* ips[] = {"10.0.0.1", "10.0.0.2"};
    BuildFakeNetChain(&g_fakeIfaddr, eths, ips, 2);

    for (int phyId = 0; phyId < 4; phyId++) {
        Affine(phyId, "hca0");
        Affine(phyId, "hca1");
    }

    std::string got[4];
    for (unsigned int i = 0; i < 4; i++) {
        NpuNicIp ip = {0};
        ASSERT_EQ(GetRoceIpFromXml(i, &ip), 0);
        got[i] = ip.addr;
    }
    EXPECT_EQ(g_driverCallCount, 32); /* 4 次调用 × 4 NPU × 2 HCA */
    EXPECT_TRUE(got[0] == "10.0.0.1" || got[0] == "10.0.0.2");
    EXPECT_NE(got[0], got[1]); /* 相邻 NPU 分到不同列 */
    EXPECT_EQ(got[0], got[2]); /* 2 列 → 第 3 个 NPU 回绕到第 1 列 */
    EXPECT_EQ(got[1], got[3]);
}

/* 枚举过滤：超长名（≥64）不进 nicNames，不产生驱动查询 */
TEST_F(NpuNicAffinityTest, Fallback_SkipLongName)
{
    S(1, 0);
    Affine(0, "hrn5_0");

    char longName[80];
    memset_s(longName, sizeof(longName), 'x', sizeof(longName) - 1);
    longName[sizeof(longName) - 1] = '\0';
    RegisterFakeHca(longName);

    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 1); /* 仅 hrn5_0 被查询：超长名在枚举期被过滤 */
}

/* 枚举上限：超过 MAX_HCA_COUNT(64) 的 HCA 被截断 */
TEST_F(NpuNicAffinityTest, Fallback_HcaCountCap)
{
    S(1, 0);
    TeardownFakeHca(); /* 清掉默认 hrn5_0，只保留本用例构造的 65 个 HCA */
    const int total = 65;
    char buf[32];
    std::vector<std::string> hcas(total);
    std::vector<std::string> eths(total);
    std::vector<std::string> ips(total);
    std::vector<const char*> ethPtrs(total);
    std::vector<const char*> ipPtrs(total);
    for (int i = 0; i < total; i++) {
        sprintf_s(buf, sizeof(buf), "cap%02d", i);
        hcas[i] = buf;
        sprintf_s(buf, sizeof(buf), "cape%02d", i);
        eths[i] = buf;
        sprintf_s(buf, sizeof(buf), "10.0.0.%d", i + 1);
        ips[i] = buf;
        SetupFakeHca(hcas[i].c_str(), eths[i].c_str());
        ethPtrs[i] = eths[i].c_str();
        ipPtrs[i] = ips[i].c_str();
        Affine(0, hcas[i].c_str());
    }
    BuildFakeNetChain(&g_fakeIfaddr, ethPtrs.data(), ipPtrs.data(), total);

    /* 只查询前 64 个（登记序即枚举序），第 65 个被上限截断；不断言具体 IP */
    NpuNicIp ip = {0};
    ASSERT_EQ(GetRoceIpFromXml(0, &ip), 0);
    EXPECT_EQ(g_driverCallCount, 64);
    const char* lastDot = strrchr(ip.addr, '.');
    ASSERT_NE(lastDot, nullptr);
    int octet = atoi(lastDot + 1);
    EXPECT_GE(octet, 1);
    EXPECT_LE(octet, total);
}

/* 非连续可见设备：只查询可见 NPU，不可见 NPU 拿不到 IP */
TEST_F(NpuNicAffinityTest, Fallback_InvisibleNpu)
{
    S(8, 0);
    SetVisibleDevices({0, 3, 7});
    TeardownFakeHca();
    SetupFakeHca("hca0", "eth0");
    SetupFakeHca("hca1", "eth1");
    const char* eths[] = {"eth0", "eth1"};
    const char* ips[] = {"10.0.0.1", "10.0.0.2"};
    BuildFakeNetChain(&g_fakeIfaddr, eths, ips, 2);

    Affine(0, "hca0");
    Affine(3, "hca1");
    Affine(7, "hca0");
    Affine(1, "hca0"); /* 不可见，不应被查询 */
    Affine(2, "hca0");

    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 6); /* 3 个可见 NPU × 2 个 HCA */
    AssertRoceIpOk(3, "10.0.0.2");
    AssertRoceIpOk(7, "10.0.0.1");
    AssertRoceIpFail(1);
    AssertRoceIpFail(2);
}

/* 驱动返回非 UB 拓扑类型（PHB/SELF）：不算亲和，无 IP 可分配 */
TEST_F(NpuNicAffinityTest, Fallback_NoUbAffinity)
{
    S(1, 0);
    TeardownFakeHca();
    SetupFakeHca("hca0", "eth0");
    SetupFakeHca("hca1", "eth1");
    const char* eths[] = {"eth0", "eth1"};
    const char* ips[] = {"10.0.0.1", "10.0.0.2"};
    BuildFakeNetChain(&g_fakeIfaddr, eths, ips, 2);
    Affine(0, "hca0", DCMI_TOPO_TYPE_PHB);
    Affine(0, "hca1", DCMI_TOPO_TYPE_SELF);
    AssertRoceIpFail(0);
}

/* HCA 名来自 libibverbs，IP 解析走 GID sysfs 路径：链接目录同样可解析 */
TEST_F(NpuNicAffinityTest, Fallback_HcaEntrySymlink)
{
    S(1, 0);
    TeardownFakeHca(); /* 清掉默认 hrn5_0 的目录与设备登记 */
    char cmd[512];
    sprintf_s(
        cmd, sizeof(cmd), "rm -rf /tmp/ut_hca_sym_target && mkdir -p /tmp/ut_hca_sym_target/real_hca/ports/1/gids");
    system(cmd);
    char gidPath[576];
    sprintf_s(gidPath, sizeof(gidPath), "/tmp/ut_hca_sym_target/real_hca/ports/1/gids/0");
    FILE* fp = fopen(gidPath, "w");
    ASSERT_NE(fp, nullptr);
    fputs("::ffff:10.0.0.1\n", fp); /* v4-mapped GID → 10.0.0.1 */
    fclose(fp);
    sprintf_s(cmd, sizeof(cmd), "mkdir -p /tmp/ut_hca");
    system(cmd);
    sprintf_s(cmd, sizeof(cmd), "ln -s /tmp/ut_hca_sym_target/real_hca /tmp/ut_hca/sym_hca");
    system(cmd);
    SetupFakeNetDev("sym_hca", "eth0");
    WriteFakePortState("sym_hca", 1, "4: ACTIVE");
    WriteFakeGidType("sym_hca", 1, 0, "RoCE v2");
    RegisterFakeHca("sym_hca");
    Affine(0, "sym_hca");

    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 1);
}

/* getifaddrs 失败时无法确认 netdev 状态：GID 路径跳过且回退失败 */
TEST_F(NpuNicAffinityTest, Fallback_HcaGidSkipWhenIfaddrsFail)
{
    S(1, 0);
    Affine(0, "hrn5_0");
    g_fakeIfaddrsFail = true;
    AssertRoceIpFail(0);
    EXPECT_EQ(g_driverCallCount, 1);
}

/* 枚举成功但所有 HCA 的 GID 表都为空（无可用地址）→ 构建成功但分配不到 IP */
TEST_F(NpuNicAffinityTest, Fallback_HcaGidMissing)
{
    S(1, 0);
    TeardownFakeNet(); /* 清掉 eth0 地址，避免 SetupFakeHca 自动生成 GID */
    ClearFakeGids("hrn5_0");
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0, TOPO_ERR_NOT_FOUND);
    EXPECT_EQ(g_driverCallCount, 1);
}

/* 可见设备数为 0 → 回退构建失败 */
TEST_F(NpuNicAffinityTest, Fallback_NpuCountZero)
{
    g_userDevCnt = 0;
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0);
}

/* 可见设备数超过上限 → 回退构建失败 */
TEST_F(NpuNicAffinityTest, Fallback_NpuCountTooLarge)
{
    g_userDevCnt = MAX_NPU_COUNT + 1;
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0);
}

/* 可枚举但解不出 IP 的 HCA：不参与分配，只亲和该 HCA 的 NPU 拿不到 IP */
TEST_F(NpuNicAffinityTest, Fallback_NicNoIp)
{
    S(2, 0);
    /* hca1 的 ports 目录存在，但 GID 表为空 → 解不出 IP */
    TeardownFakeHca();
    SetupFakeHca("hca0", "eth0");
    SetupFakeHca("hca1", "eth1");
    const char* eths[] = {"eth0", "eth1"};
    const char* ips[] = {"10.0.0.1", NULL}; /* hca1 的 eth1 无地址 → 解不出 IP */
    BuildFakeNetChain(&g_fakeIfaddr, eths, ips, 2);

    Affine(0, "hca0");
    Affine(1, "hca1");

    AssertRoceIpOk(0, "10.0.0.1");
    AssertRoceIpFail(1);
    EXPECT_EQ(g_driverCallCount, 8); /* 两次调用 × 2 NPU × 2 HCA */
}

/* XML 可用时优先 XML 路径，驱动接口不被调用 */
TEST_F(NpuNicAffinityTest, Fallback_PriorityOverXml)
{
    S(2, 2);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    g_pi[1].domain = 0;
    g_pi[1].bdf_busid = 4;
    g_pi[1].bdf_deviceid = 0;
    g_pi[1].bdf_funcid = 0;
    /* 若误走回退，驱动会收到查询；XML 优先 → 计数应保持 0（hrn5_0 来自 SetUp 默认 fixture） */
    Affine(0, "hrn5_0");
    Affine(1, "hrn5_0");

    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"hrn5_0\"/>\n</nic>\n"
      "<pci busid=\"0000:03:00.0\"/>\n<pci busid=\"0000:04:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");
    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 0);
}

/* 驱动拓扑接口整体不可用（所有查询失败）→ 回退构建失败，不产出空亲和矩阵 */
TEST_F(NpuNicAffinityTest, Fallback_DriverQueryFail)
{
    S(1, 0);
    SetDriverMode(DRIVER_LOAD_FAIL);
    Affine(0, "hrn5_0"); /* 驱动接口不可用，登记项也不生效 */
    AssertRoceIpFail(0, TOPO_ERR_INTERNAL);
    EXPECT_EQ(g_driverCallCount, 1); /* 查询已发出，因全部失败而整体报错 */
}

/* logicId 与 phyId 不一致：驱动查询必须用 logicId，用 phyId 会查错设备（容器/虚拟化场景） */
TEST_F(NpuNicAffinityTest, Fallback_LogicIdMapping)
{
    S(1, 0);
    /* mockcpp 先注册者优先生效，需先定向清除 SetUp 的 identity stub，再注册 logicId 偏移映射 */
    GlobalMockObject::reset((const void*)hal_get_logicid_from_userdevid);
    MOCKER(hal_get_logicid_from_userdevid)
        .stubs()
        .with(mockcpp::any(), mockcpp::any())
        .will(mockcpp::invoke(mock_logicidShifted));
    /* 登记在 phyId 上：logicId 查询找不到 → 分配失败 */
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0);

    /* 同一 HCA 再登记到 logicId 上 → 分配成功（遗留的 phyId 登记项不影响 logicId 查询） */
    Affine(100, "hrn5_0");
    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 2); /* 两次构建各查询一次 */
}

/* 部分 HCA 驱动不识别（查询失败）：跳过失败 HCA，其余 HCA 仍正常建亲和 */
TEST_F(NpuNicAffinityTest, Fallback_PartialQueryFail)
{
    S(2, 0);
    SetDriverMode(DRIVER_UNKNOWN_NIC_FAIL); /* 未登记的 HCA 一律返回 -1，模拟驱动不认识的 IB 设备 */
    TeardownFakeHca();
    SetupFakeHca("hca0", "eth0");
    SetupFakeHca("hca1", "eth1");
    SetupFakeHca("unknown0", "eth2");
    SetupFakeHca("unknown1", "eth3");
    const char* eths[] = {"eth0", "eth1", "eth2", "eth3"};
    const char* ips[] = {"10.0.0.1", "10.0.0.2", "172.17.0.2", "172.17.0.1"};
    BuildFakeNetChain(&g_fakeIfaddr, eths, ips, 4);
    Affine(0, "hca0");
    Affine(1, "hca0");

    /* 未登记的 HCA 会被查询但失败跳过，不进亲和矩阵；NPU0/NPU1 只亲和 hca0 */
    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 8); /* 单次构建 2 NPU × 4 HCA（其中 4 次查询失败被跳过） */
    AssertRoceIpOk(1, "10.0.0.1");
}

/* XML 含 NIC 但 NPU 的 BDF 全不匹配（亲和矩阵为空）→ 回退驱动接口，且 XML 残留状态被清理 */
TEST_F(NpuNicAffinityTest, Fallback_XmlEmptyAffinity)
{
    S(1, 1);
    g_pi[0].domain = 0;
    g_pi[0].bdf_busid = 3;
    g_pi[0].bdf_deviceid = 0;
    g_pi[0].bdf_funcid = 0;
    Affine(0, "hrn5_0"); /* 驱动侧亲和枚举出的 hrn5_0 */

    /* XML 的 NPU busid(0000:ff:00.0) 与实际 BDF(0000:03:00.0) 不匹配 → 矩阵为空；
       XML 中的 NIC 名 xscale_9 不在 /tmp/ut_hca 中，用于校验 XML 残留已被清理 */
    W("<system version=\"1.0\">\n<cpu numaid=\"0\">\n"
      "<pci busid=\"0000:01:00.0\">\n"
      "<nic>\n<net name=\"xscale_9\"/>\n</nic>\n"
      "<pci busid=\"0000:ff:00.0\"/>\n"
      "</pci>\n</cpu>\n</system>\n");

    AssertRoceIpOk(0, "10.0.0.1");
    EXPECT_EQ(g_driverCallCount, 1); /* 仅枚举出的 hrn5_0 被查询：若 xscale_9 残留，查询数会变成 2 */
}

/* 全部 NPU 不可见（零查询）→ 回退构建失败，而非空亲和矩阵静默成功 */
TEST_F(NpuNicAffinityTest, Fallback_AllNpusInvisible)
{
    S(2, 0);
    SetVisibleDevices({});
    Affine(0, "hrn5_0");
    AssertRoceIpFail(0, TOPO_ERR_INTERNAL);
    EXPECT_EQ(g_driverCallCount, 0); /* 没有任何查询发出，整体报错 */
}
