/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <thread>
#include <time.h>
#include <mockcpp/mokc.h>
#include <mockcpp/mockcpp.hpp>
#include <cstdlib>
#include <string>
#include <stdint.h>
#include <ctype.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <stdarg.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <net/if_arp.h>
#include <netpacket/packet.h>
#include <arpa/inet.h>
#include <cstring>
#include <memory>
#include <vector>
#include <pthread.h>
#include <map>
#include "nlohmann/json.hpp"
#include "securec.h"
#include "topo_addr_info.h"
#include "topo_addr_info_log.h"
#include "rank_info_types.h"
#include "hal.h"
#include "product_server.h"

extern "C" int load_dcmi();
extern "C" void reinit();
extern "C" const UBEntity* GetUBEntityByFilter(const UEList* ueList, int dieId, int ueId, int type);

/* 链接时用 --wrap 把 getifaddrs 替换为测试桩 __wrap_getifaddrs，桩返回
   UtSetGetifaddrsResult 写入的链表，用例因此不依赖运行机器的真实网卡。
   每个 IfaddrNodeDesc 描述链表中的一个节点（网卡名、UP/DOWN 状态、地址类型、链路类型、MAC、IP），
   BuildIfaddrsFromLinks 将其转成 ifaddrs 链表，UtFreeIfaddrsChain 负责释放；
   UtSetSprintfFail 控制 __wrap_sprintf_s 返回失败，用于验证格式化失败分支。
   以上 Ut* 函数均定义在 ut_npu_nic_affinity.cc。 */
extern "C" void UtSetGetifaddrsResult(struct ifaddrs* head);
extern "C" void UtSetGetifaddrsFail(bool fail);
extern "C" void UtFreeIfaddrsChain(struct ifaddrs* head);
extern "C" void UtSetSprintfFail(bool fail);

/* 节点类型：Packet 为 AF_PACKET 链路层条目，Ipv4/Ipv6 为 IP 条目，NullAddr 的 ifa_addr 为 NULL */
enum IfaddrNodeType { IFADDR_NODE_PACKET, IFADDR_NODE_IPV4, IFADDR_NODE_IPV6, IFADDR_NODE_NULL_ADDR };

/* 一个 ifaddrs 节点的描述：ip 仅 Ipv4/Ipv6 使用，hatype/mac 仅 Packet 使用 */
struct IfaddrNodeDesc {
    const char* name;
    unsigned int flags;
    IfaddrNodeType type;
    unsigned short hatype;
    unsigned char mac[6];
    const char* ip;
};

static IfaddrNodeDesc
PacketNode(const char* name, unsigned int flags, unsigned short hatype, const unsigned char (&mac)[6])
{
    IfaddrNodeDesc node = {name, flags, IFADDR_NODE_PACKET, hatype, {0}, NULL};
    memcpy(node.mac, mac, sizeof(node.mac));
    return node;
}

static IfaddrNodeDesc Ipv4Node(const char* name, unsigned int flags, const char* ip)
{
    return {name, flags, IFADDR_NODE_IPV4, 0, {0}, ip};
}

static IfaddrNodeDesc Ipv6Node(const char* name, unsigned int flags, const char* ip)
{
    return {name, flags, IFADDR_NODE_IPV6, 0, {0}, ip};
}

static IfaddrNodeDesc NullAddrNode(const char* name, unsigned int flags)
{
    return {name, flags, IFADDR_NODE_NULL_ADDR, 0, {0}, NULL};
}

/* 按入参顺序把节点描述转成 ifaddrs 链表；ifa_addr 的内存由 UtFreeIfaddrsChain 释放 */
static void BuildIfaddrsFromLinks(struct ifaddrs** outHead, const IfaddrNodeDesc* list, int n)
{
    struct ifaddrs* head = NULL;
    struct ifaddrs* tail = NULL;
    for (int i = 0; i < n; i++) {
        struct ifaddrs* ifa = (struct ifaddrs*)calloc(1, sizeof(struct ifaddrs));
        ASSERT_NE(ifa, nullptr);
        ifa->ifa_name = strdup(list[i].name);
        ASSERT_NE(ifa->ifa_name, nullptr);
        ifa->ifa_flags = list[i].flags;
        switch (list[i].type) {
            case IFADDR_NODE_PACKET: {
                struct sockaddr_ll* sll = (struct sockaddr_ll*)calloc(1, sizeof(struct sockaddr_ll));
                ASSERT_NE(sll, nullptr);
                sll->sll_family = AF_PACKET;
                sll->sll_hatype = list[i].hatype;
                sll->sll_halen = sizeof(list[i].mac);
                memcpy(sll->sll_addr, list[i].mac, sizeof(list[i].mac));
                ifa->ifa_addr = (struct sockaddr*)sll;
                break;
            }
            case IFADDR_NODE_IPV4: {
                struct sockaddr_in* sin = (struct sockaddr_in*)calloc(1, sizeof(struct sockaddr_in));
                ASSERT_NE(sin, nullptr);
                sin->sin_family = AF_INET;
                ASSERT_EQ(inet_pton(AF_INET, list[i].ip, &sin->sin_addr), 1);
                ifa->ifa_addr = (struct sockaddr*)sin;
                break;
            }
            case IFADDR_NODE_IPV6: {
                struct sockaddr_in6* sin6 = (struct sockaddr_in6*)calloc(1, sizeof(struct sockaddr_in6));
                ASSERT_NE(sin6, nullptr);
                sin6->sin6_family = AF_INET6;
                ASSERT_EQ(inet_pton(AF_INET6, list[i].ip, &sin6->sin6_addr), 1);
                ifa->ifa_addr = (struct sockaddr*)sin6;
                break;
            }
            default:
                break;
        }
        if (tail == NULL) {
            head = ifa;
        } else {
            tail->ifa_next = ifa;
        }
        tail = ifa;
    }
    *outHead = head;
}

/**
 * @brief 将32字符十六进制字符串转为16字节二进制数组
 * @param hex_str  输入：32位十六进制字符串（必须以'\0'结尾）
 * @param bin_out  输出：16字节uint8_t数组
 * @return 成功0，失败-1（非法字符）
 */
int hex32_to_bin16(const char* hex_str, uint8_t* bin_out)
{
    for (int i = 0; i < 16; i++) {
        // 取两个十六进制字符
        char c1 = hex_str[2 * i];
        char c2 = hex_str[2 * i + 1];

        // 转数字（0-15）
        int h1 = tolower((unsigned char)c1);
        int h2 = tolower((unsigned char)c2);

        h1 = (h1 >= '0' && h1 <= '9') ? h1 - '0' : (h1 >= 'a' && h1 <= 'f') ? 10 + h1 - 'a' : -1;

        h2 = (h2 >= '0' && h2 <= '9') ? h2 - '0' : (h2 >= 'a' && h2 <= 'f') ? 10 + h2 - 'a' : -1;

        // 非法字符检查
        if (h1 < 0 || h2 < 0)
            return -1;

        // 组合成1字节：高4位 + 低4位
        bin_out[i] = (h1 << 4) | h2;
    }
    return 0;
}

/* UT 日志回调：截获 TOPO_* 宏输出到全局缓冲，供用例做关键字断言。
 * 因多线程用例会并发触发日志，对 g_utLogLines 加锁保证线程安全。 */
static std::vector<std::string> g_utLogLines;
static pthread_mutex_t g_utLogMutex = PTHREAD_MUTEX_INITIALIZER;

static void UtLogRecord(int moduleId, int level, const char* fmt, ...)
{
    char buf[1024] = {0};
    va_list args;
    va_start(args, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    printf("[UT_TOPO] %s\n", buf);
    pthread_mutex_lock(&g_utLogMutex);
    g_utLogLines.push_back(buf);
    pthread_mutex_unlock(&g_utLogMutex);
}

static int UtCheckLogLevel(int moduleId, int logLevel) { return 1; }

static void UtLogReset()
{
    pthread_mutex_lock(&g_utLogMutex);
    g_utLogLines.clear();
    pthread_mutex_unlock(&g_utLogMutex);
}

static bool UtLogContains(const std::string& keyword)
{
    bool found = false;
    pthread_mutex_lock(&g_utLogMutex);
    for (const auto& line : g_utLogLines) {
        if (line.find(keyword) != std::string::npos) {
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_utLogMutex);
    return found;
}

/* 文件操作 mock：拦截 fopen/fstat/fread/fclose，隔离 /etc/hccl_rootinfo.json。
 * 默认让该路径 fopen 返回 NULL，使 PassThrough 失败，避免真实文件干扰用例。 */
static struct {
    int passthrough_enable;      /* 1: 对 /etc/hccl_rootinfo.json 返回 tmpfile，启用 PassThrough 路径 */
    int fstat_fail;              /* 1: fstat 返回 -1 */
    size_t fread_short_read;     /* >0: fread 仅返回该字节数（一次性） */
    const char* tmpfile_content; /* passthrough 时写入 tmpfile 的内容 */
    FILE* mock_fp;               /* 最近一次 mock 出的 tmpfile */
    int mock_fclose_cnt;         /* mock_fp 被 fclose 的次数 */
} g_fileMock = {0, 0, 0, NULL, NULL, 0};

/* __real_* 由链接器 --wrap 选项解析，此处仅提供声明供编译器类型检查 */
extern "C" FILE* __real_fopen(const char* path, const char* mode);
extern "C" int __real_fstat(int fd, struct stat* buf);
extern "C" size_t __real_fread(void* ptr, size_t size, size_t nmemb, FILE* stream);
extern "C" int __real_stat(const char* path, struct stat* buf);
extern "C" int __real_fclose(FILE* stream);

/* 只统计 mock 出的 tmpfile：其余 fclose（其他库/用例自身）不计数，避免无关调用干扰断言 */
extern "C" int __wrap_fclose(FILE* stream)
{
    if (stream != NULL && stream == g_fileMock.mock_fp) {
        g_fileMock.mock_fclose_cnt++;
    }
    return __real_fclose(stream);
}

/* 对 /etc/hccl_rootinfo.json 默认 stat 失败，使 TopoAddrInfoGetSize 走 mainboard_id 路径 */
extern "C" int __wrap_stat(const char* path, struct stat* buf)
{
    if (path != NULL && strcmp(path, "/etc/hccl_rootinfo.json") == 0) {
        errno = ENOENT;
        return -1;
    }
    return __real_stat(path, buf);
}

/* 拦截 /etc/hccl_rootinfo.json：默认返回 NULL 让 PassThrough 失败；
 * passthrough_enable 时返回 tmpfile，由调用方 fclose，不持有引用避免 double free */
extern "C" FILE* __wrap_fopen(const char* path, const char* mode)
{
    if (path != NULL && strcmp(path, "/etc/hccl_rootinfo.json") == 0) {
        if (!g_fileMock.passthrough_enable) {
            return NULL;
        }
        FILE* fp = tmpfile();
        if (fp == NULL) {
            return NULL;
        }
        g_fileMock.mock_fp = fp;
        g_fileMock.mock_fclose_cnt = 0;
        if (g_fileMock.tmpfile_content != NULL) {
            size_t n = strlen(g_fileMock.tmpfile_content);
            fwrite(g_fileMock.tmpfile_content, 1, n, fp);
            rewind(fp);
        }
        return fp;
    }
    return __real_fopen(path, mode);
}

extern "C" int __wrap_fstat(int fd, struct stat* buf)
{
    if (g_fileMock.fstat_fail) {
        errno = EIO;
        return -1;
    }
    return __real_fstat(fd, buf);
}

extern "C" size_t __wrap_fread(void* ptr, size_t size, size_t nmemb, FILE* stream)
{
    if (g_fileMock.fread_short_read > 0) {
        size_t ret = g_fileMock.fread_short_read;
        g_fileMock.fread_short_read = 0; /* 一次性触发 */
        return ret;
    }
    return __real_fread(ptr, size, nmemb, stream);
}

static void FileMockReset()
{
    g_fileMock.passthrough_enable = 0;
    g_fileMock.fstat_fail = 0;
    g_fileMock.fread_short_read = 0;
    g_fileMock.tmpfile_content = NULL;
    g_fileMock.mock_fp = NULL;
    g_fileMock.mock_fclose_cnt = 0;
}

class TopoAddrInfoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TopoAddrInfo tests set up." << std::endl; }

    static void TearDownTestCase() { std::cout << "TopoAddrInfo tests tear down." << std::endl; }

    virtual void SetUp()
    {
        FileMockReset();
        UtLogReset();
        MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_DEFAULT));
        g_topo_DlogRecord = UtLogRecord;
        g_topo_CheckLogLevel = UtCheckLogLevel;
        std::cout << "A Test case in TopoAddrInfoTest SetUP" << std::endl;
    }

    virtual void TearDown()
    {
        FileMockReset();
        g_topo_DlogRecord = NULL;
        g_topo_CheckLogLevel = NULL;
        GlobalMockObject::verify();
        std::cout << "A Test case in TopoAddrInfoTest TearDown" << std::endl;
    }
};

TEST_F(TopoAddrInfoTest, Ut_get_mainbaord_id)
{
    unsigned int mainboard_id = 0;
    int ret = hal_get_mainboard_id(0, &mainboard_id);
    // check
    EXPECT_EQ(mainboard_id, 0);
    EXPECT_EQ(ret, -1);
}

TEST_F(TopoAddrInfoTest, Ut_Card_2Px)
{
    unsigned int m = 3;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(0));

    unsigned int xx = 0;
    int ret = hal_get_mainboard_id(0, &xx);
    EXPECT_EQ(xx, 3);
    EXPECT_EQ(ret, 0);
}

/**
 * 验证标卡2P场景
 */
TEST_F(TopoAddrInfoTest, Ut_Card_2P)
{
    // mock data
    unsigned int m = 0x6A;
    char drv_path[256] = "/usr/local/Ascend2";
    dcmi_urma_eid_info_t eidList[MAX_EID_NUM];
    hex32_to_bin16("000000000000000000100000dfdf0020", eidList[0].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0028", eidList[1].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0030", eidList[2].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0051", eidList[3].eid.raw);
    size_t eidNum = 4;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(hal_get_eid_list_by_phy_id)
        .stubs()
        .with(mockcpp::any(), outBoundP(eidList, eidNum * sizeof(dcmi_urma_eid_info_t)), outBoundP(&eidNum))
        .will(returnValue(0));

    char* buf = (char*)malloc(4096);
    memset(buf, 0x00, 4096);
    size_t bufSize = 4096;
    int x = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(x, 0);
    printf("[%s]\n", buf);
    EXPECT_TRUE(strstr(buf, "dfdf0051") != 0); // 2P使用portgroup通信，验证portgroup的EID在地址信息中
    free(buf);
}

TEST_F(TopoAddrInfoTest, Ut_Card_2P_GetSize)
{
    // mock data
    unsigned int m = 0x6A;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(0));
    size_t bufSize = 0;
    int ret = TopoAddrInfoGetSize(0, &bufSize);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(bufSize, 2048);
}

TEST_F(TopoAddrInfoTest, Ut_Card_4P)
{
    // mock data
    unsigned int mainboard_id = 0x6C;
    char drv_path[256] = "/usr/local/Ascend2";
    dcmi_urma_eid_info_t eidList[MAX_EID_NUM];
    memset_s(eidList, MAX_EID_NUM * sizeof(dcmi_urma_eid_info_t), 0x00, MAX_EID_NUM * sizeof(dcmi_urma_eid_info_t));

    hex32_to_bin16("000000000000000000100000dfdf0020", eidList[0].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0028", eidList[1].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0030", eidList[2].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0051", eidList[3].eid.raw);
    size_t eidNum = 4;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(hal_get_eid_list_by_phy_id)
        .stubs()
        .with(mockcpp::any(), outBoundP(eidList, eidNum * sizeof(dcmi_urma_eid_info_t)), outBoundP(&eidNum))
        .will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset(buf, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);
    // 4P使用直连口
    EXPECT_TRUE(strstr(buf, "dfdf0051") == NULL);
    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_get_pod_rootinfo_size)
{
    unsigned int mainboardId = 0x07;
    const size_t exceptedSize = 2048;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboardId)).will(returnValue(0));
    size_t size = 0;
    int ret = TopoAddrInfoGetSize(0, &size);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(size, exceptedSize);
}

TEST_F(TopoAddrInfoTest, ut_get_unknow_rootinfo_size)
{
    unsigned int mainboardId = 0x100;
    const size_t exceptedSize = 4096;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboardId)).will(returnValue(0));
    size_t size = 0;
    int ret = TopoAddrInfoGetSize(0, &size);
    EXPECT_EQ(ret, 0);
    EXPECT_EQ(size, exceptedSize);
}

/**
 * 打桩Atlas 950 SuperPoD
 */
void mock_spod_info_for_pod(UEList& ueList)
{
    unsigned int mainboard_id = 0x07;
    char drv_path[256] = "/usr/local/Ascend2";
    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1; // server_index对应local id为8
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));
}

/**
 * 构造一个PoD中的NPU的地址信息， 并检查是否正确
 */
TEST_F(TopoAddrInfoTest, ut_rootinfo_for_pod)
{
    // mock start
    UEList ueList;
    memset_s(&ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000001020000100000df100200", ueList.ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("000000000002020000100000df100300", ueList.ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("00000000003f020000100000df100b00", ueList.ueList[0].eidList[2].eid.raw);
    ueList.ueList[0].eidNum = 3;

    hex32_to_bin16("000000000000030000100000df100100", ueList.ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000003f030000100000df100c00", ueList.ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000008030000100000df100900", ueList.ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000007030000100000df100800", ueList.ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("000000000006030000100000df100700", ueList.ueList[1].eidList[4].eid.raw);
    hex32_to_bin16("000000000005030000100000df100600", ueList.ueList[1].eidList[5].eid.raw);
    hex32_to_bin16("000000000004030000100000df100500", ueList.ueList[1].eidList[6].eid.raw);
    hex32_to_bin16("000000000003030000100000df100400", ueList.ueList[1].eidList[7].eid.raw);
    ueList.ueList[1].eidNum = 8;

    hex32_to_bin16("000000000040020000100000df101100", ueList.ueList[2].eidList[0].eid.raw);
    hex32_to_bin16("00000000007f020000100000df101b00", ueList.ueList[2].eidList[1].eid.raw);
    hex32_to_bin16("000000000046020000100000df101700", ueList.ueList[2].eidList[2].eid.raw);
    hex32_to_bin16("000000000045020000100000df101600", ueList.ueList[2].eidList[3].eid.raw);
    hex32_to_bin16("000000000043020000100000df101400", ueList.ueList[2].eidList[4].eid.raw);
    hex32_to_bin16("000000000042020000100000df101300", ueList.ueList[2].eidList[5].eid.raw);
    hex32_to_bin16("000000000041020000100000df101200", ueList.ueList[2].eidList[6].eid.raw);
    ueList.ueList[2].eidNum = 7;

    hex32_to_bin16("000000000044030000100000df101500", ueList.ueList[3].eidList[0].eid.raw);
    hex32_to_bin16("000000000047030000100000df101800", ueList.ueList[3].eidList[1].eid.raw);
    hex32_to_bin16("00000000007f030000100000df101c00", ueList.ueList[3].eidList[2].eid.raw);
    ueList.ueList[3].eidNum = 3;
    ueList.ueNum = 4;
    mock_spod_info_for_pod(ueList);
    // mock end
    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    EXPECT_TRUE(strstr(buf, "\"local_id\": 8") != NULL);
    // 校验PG口EID在地址信息中
    EXPECT_TRUE(strstr(buf, "000000000000030000100000df100100") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000003030000100000df100400") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000004030000100000df100500") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000005030000100000df100600") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000006030000100000df100700") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000007030000100000df100800") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000008030000100000df100900") != NULL);
    // 校验mesh层net type正确
    EXPECT_TRUE(strstr(buf, "TOPO_FILE_DESC") != NULL);
    // 校验clos层net type正确
    EXPECT_TRUE(strstr(buf, "CLOS") != NULL);
    free(buf);
}

/**
 * 构造pod机型添加UB_RTP Entity，验证在UB_RTP影响下，能够选择到正确的mesh UB Entity
 */
TEST_F(TopoAddrInfoTest, ut_rootinfo_for_pod_ub_rtp)
{
    // mock start
    UEList ueList;
    memset_s(&ueList, sizeof(UEList), 0x00, sizeof(UEList));
    // 添加一个UB_RTP EID
    hex32_to_bin16("0000000000080a8000100000df001101", ueList.ueList[0].eidList[0].eid.raw);
    ueList.ueList[0].eidNum = 1;

    // 添加一个mesh的UB Entity
    hex32_to_bin16("000000000000030000100000df100100", ueList.ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000003f030000100000df100c00", ueList.ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000008030000100000df100900", ueList.ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000007030000100000df100800", ueList.ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("000000000006030000100000df100700", ueList.ueList[1].eidList[4].eid.raw);
    hex32_to_bin16("000000000005030000100000df100600", ueList.ueList[1].eidList[5].eid.raw);
    hex32_to_bin16("000000000004030000100000df100500", ueList.ueList[1].eidList[6].eid.raw);
    hex32_to_bin16("000000000003030000100000df100400", ueList.ueList[1].eidList[7].eid.raw);
    ueList.ueList[1].eidNum = 8;
    ueList.ueNum = 2;
    mock_spod_info_for_pod(ueList);
    // mock end
    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    EXPECT_TRUE(strstr(buf, "\"local_id\": 8") != NULL);
    // 校验PG口EID在地址信息中
    EXPECT_TRUE(strstr(buf, "000000000000030000100000df100100") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000003030000100000df100400") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000004030000100000df100500") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000005030000100000df100600") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000006030000100000df100700") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000007030000100000df100800") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000008030000100000df100900") != NULL);
    // 校验mesh层net type正确
    EXPECT_TRUE(strstr(buf, "TOPO_FILE_DESC") != NULL);
    // 校验clos层net type正确
    EXPECT_TRUE(strstr(buf, "CLOS") != NULL);
    // 校验UB_RTP未被选中
    EXPECT_TRUE(strstr(buf, "0000000000080a8000100000df001101") == NULL);
    free(buf);
}

int mock_dcmi_init()
{
    // 模拟初始化耗时
    sleep(1);
    return 0;
}

int mock_dcmiv2_get_mainboard_id(int npu_id, unsigned int* mainboard_id)
{
    *mainboard_id = 0x07;
    return 0;
}

// 预期整个生命周期只会被调用1次
int mock_get_logicid_from_chipphy_id(unsigned int phyId, unsigned int* logicId)
{
    *logicId = phyId;
    return 0;
}

int mock_aclrtGetLogicDevIdByPhyDevId(const int phyId, int* const logicId)
{
    *logicId = phyId;
    return 0;
}

int mock_convertId(const int inputId, int* const outputId)
{
    *outputId = inputId;
    return 0;
}

int mock_halGetDeviceInfo(unsigned int devId, uint32_t moduleType, int32_t infoType, int64_t* value)
{
    *value = 0x07;
    return 0;
}

int mock_aclrtGetDeviceCount(uint32_t* count)
{
    *count = 0;
    return 0;
}

void* mock_dlsym(void* handle, const char* symbol)
{
    if (strcmp(symbol, "dcmiv2_init") == 0) {
        return (void*)mock_dcmi_init;
    }
    if (strcmp(symbol, "dcmiv2_get_mainboard_id") == 0) {
        return (void*)mock_dcmiv2_get_mainboard_id;
    }
    if (strcmp(symbol, "dcmiv2_get_dev_id_from_chip_phyid") == 0
        || strcmp(symbol, "dcmiv2_get_dev_id_by_chip_phy_id") == 0) {
        return (void*)mock_get_logicid_from_chipphy_id;
    }

    if (strcmp(symbol, "aclrtGetLogicDevIdByPhyDevId") == 0) {
        return (void*)mock_aclrtGetLogicDevIdByPhyDevId;
    }

    if (strcmp(symbol, "aclrtGetUserDevIdByPhyDevId") == 0) {
        return (void*)mock_convertId;
    }

    if (strcmp(symbol, "aclrtGetLogicDevIdByUserDevId") == 0) {
        return (void*)mock_convertId;
    }

    if (strcmp(symbol, "aclrtGetPhyDevIdByUserDevId") == 0) {
        return (void*)mock_convertId;
    }

    if (strcmp(symbol, "aclrtGetDeviceCount") == 0) {
        return (void*)mock_aclrtGetDeviceCount;
    }

    if (strcmp(symbol, "halGetDeviceInfo") == 0) {
        return (void*)mock_halGetDeviceInfo;
    }
    return (void*)0x1;
}

void* mock_dlopen(const char* filename, int flag) { return (void*)0x1; }

TEST_F(TopoAddrInfoTest, ut_multi_init)
{
    // mock data
    unsigned int mainBoardId1 = 0;
    unsigned int mainBoardId2 = 0;
    unsigned int expectedMainboardId = 0x07;
    MOCKER(hal_dlopen).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(mock_dlopen));
    MOCKER(hal_dlsym).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(mock_dlsym));
    hal_get_mainboard_id(0, &mainBoardId1);
    EXPECT_EQ(mainBoardId1, expectedMainboardId);
    // 连续初始化两次，模拟多线程初始化，第二次进入等待状态
    hal_get_mainboard_id(0, &mainBoardId2);
    EXPECT_EQ(mainBoardId2, expectedMainboardId);
}

/**
 * 验证多线程并发调用
 */
TEST_F(TopoAddrInfoTest, ut_multi_thread_init)
{
    // mock data
    unsigned int expectedMainboardId = 0x07;
    MOCKER(hal_dlopen).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(mock_dlopen));
    MOCKER(hal_dlsym).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(mock_dlsym));
    std::vector<std::thread> ts;
    constexpr int testThreadNum = 16;
    std::vector<unsigned int> mids(testThreadNum, 0);
    std::vector<int> rets(testThreadNum, 0);
    for (int i = 0; i < testThreadNum; i++) {
        ts.emplace_back([i, &mids, &rets] {
            rets[i] = hal_get_mainboard_id(0, &mids[i]);
        });
    }
    for (int i = 0; i < testThreadNum; i++) {
        ts[i].join();
        EXPECT_EQ(rets[i], 0);
        EXPECT_EQ(mids[i], expectedMainboardId);
    }
}

void mock_uelist_for_server_with_uboe(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000000020000100000df000101", ueList->ueList[0].eidList[0].eid.raw);
    ueList->ueList[0].eidNum = 1;
    hex32_to_bin16("000000000001030000100000df000201", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000003f030000100000df000b01", ueList->ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000008030000100000df000901", ueList->ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000007030000100000df000801", ueList->ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("000000000006030000100000df000701", ueList->ueList[1].eidList[4].eid.raw);
    hex32_to_bin16("000000000005030000100000df000601", ueList->ueList[1].eidList[5].eid.raw);
    hex32_to_bin16("000000000004030000100000df000501", ueList->ueList[1].eidList[6].eid.raw);
    hex32_to_bin16("000000000003030000100000df000401", ueList->ueList[1].eidList[7].eid.raw);
    hex32_to_bin16("000000000002030000100000df000301", ueList->ueList[1].eidList[8].eid.raw);
    ueList->ueList[1].eidNum = 9;
    hex32_to_bin16("000000000040020000100000df001101", ueList->ueList[2].eidList[0].eid.raw);
    ueList->ueList[2].eidNum = 1;
    hex32_to_bin16("000000000041050000100000df001200", ueList->ueList[3].eidList[0].eid.raw);
    hex32_to_bin16("00000000007f050000100000df001b00", ueList->ueList[3].eidList[1].eid.raw);
    hex32_to_bin16("000000000047050000100000df001800", ueList->ueList[3].eidList[2].eid.raw);
    hex32_to_bin16("000000000046050000100000df001700", ueList->ueList[3].eidList[3].eid.raw);
    hex32_to_bin16("000000000045050000100000df001600", ueList->ueList[3].eidList[4].eid.raw);
    hex32_to_bin16("000000000044050000100000df001500", ueList->ueList[3].eidList[5].eid.raw);
    hex32_to_bin16("000000000043050000100000df001400", ueList->ueList[3].eidList[6].eid.raw);
    hex32_to_bin16("000000000042050000100000df001300", ueList->ueList[3].eidList[7].eid.raw);
    ueList->ueList[3].eidNum = 8;
    hex32_to_bin16("0000000000ff0ac0000000000a140200", ueList->ueList[4].eidList[0].eid.raw); // 这一条是UBOE的EID
    hex32_to_bin16("0000000000fffec0000000006a610c00", ueList->ueList[4].eidList[1].eid.raw);
    ueList->ueList[4].eidNum = 2;
    ueList->ueNum = 5;
}

void mock_uelist_for_server_without_uboe(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000000020000100000df000101", ueList->ueList[0].eidList[0].eid.raw);
    ueList->ueList[0].eidNum = 1;
    hex32_to_bin16("000000000001030000100000df000201", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000003f030000100000df000b01", ueList->ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000008030000100000df000901", ueList->ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000007030000100000df000801", ueList->ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("000000000006030000100000df000701", ueList->ueList[1].eidList[4].eid.raw);
    hex32_to_bin16("000000000005030000100000df000601", ueList->ueList[1].eidList[5].eid.raw);
    hex32_to_bin16("000000000004030000100000df000501", ueList->ueList[1].eidList[6].eid.raw);
    hex32_to_bin16("000000000003030000100000df000401", ueList->ueList[1].eidList[7].eid.raw);
    hex32_to_bin16("000000000002030000100000df000301", ueList->ueList[1].eidList[8].eid.raw);
    ueList->ueList[1].eidNum = 9;
    hex32_to_bin16("000000000040020000100000df001101", ueList->ueList[2].eidList[0].eid.raw);
    ueList->ueList[2].eidNum = 1;
    hex32_to_bin16("000000000041030000100000df001200", ueList->ueList[3].eidList[0].eid.raw);
    hex32_to_bin16("00000000007f030000100000df001b00", ueList->ueList[3].eidList[1].eid.raw);
    hex32_to_bin16("000000000047030000100000df001800", ueList->ueList[3].eidList[2].eid.raw);
    hex32_to_bin16("000000000046030000100000df001700", ueList->ueList[3].eidList[3].eid.raw);
    hex32_to_bin16("000000000045030000100000df001600", ueList->ueList[3].eidList[4].eid.raw);
    hex32_to_bin16("000000000044030000100000df001500", ueList->ueList[3].eidList[5].eid.raw);
    hex32_to_bin16("000000000043030000100000df001400", ueList->ueList[3].eidList[6].eid.raw);
    hex32_to_bin16("000000000042030000100000df001300", ueList->ueList[3].eidList[7].eid.raw);
    ueList->ueList[3].eidNum = 8;
    ueList->ueNum = 4;
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_server_no_uboe1)
{
    /*
    模拟无UBOE机型， 但是输入有UBOE机型的配置，且已配置UBOE IP地址
    输入UBOE机型EID，但该机型没有UBOE, 因此即使输入了UBOE的UE会被过滤掉
    预期正常输出，但是不带UBOE IP地址
    */
    unsigned int mainboard_id = 0x25; // 这种机型没有UBOE
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_server_with_uboe(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    // 校验MESH
    EXPECT_TRUE(strstr(buf, "000000000041050000100000df001200") != NULL);
    EXPECT_TRUE(strstr(buf, "00000000007f050000100000df001b00") == NULL); // mesh中的PG不在其中
    EXPECT_TRUE(strstr(buf, "000000000047050000100000df001800") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000046050000100000df001700") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000045050000100000df001600") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000044050000100000df001500") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000043050000100000df001400") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000042050000100000df001300") != NULL);

    // 校验UBOE IP, 不应该存在
    EXPECT_TRUE(strstr(buf, "10.10.20.2") == NULL); // 虽然有UBOE IP，但是mainboard机型不带UBOE

    // 校验clos端口必须都在
    for (int i = 1; i <= 8; i++) {
        char port[32] = {0};
        sprintf_s(port, sizeof(port), "0/%d", i);
        EXPECT_TRUE(strstr(buf, port) != NULL);
    }

    // 校验mesh层net type正确
    EXPECT_TRUE(strstr(buf, "TOPO_FILE_DESC") != NULL);
    // 校验clos层net type正确
    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_server_no_uboe2)
{
    /*
    模拟无UBOE机型， 但是输入无UBOE机型的urma配置，未配置UBOE IP地址
    预期正常输出
    */
    unsigned int mainboard_id = 0x27; // 这种机型没有UBOE
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_server_without_uboe(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    // 校验MESH, 未配置UBOE，FE ID是3
    EXPECT_TRUE(strstr(buf, "000000000041030000100000df001200") != NULL);
    EXPECT_TRUE(strstr(buf, "00000000007f030000100000df001b00") == NULL); // mesh中的PG不在其中
    EXPECT_TRUE(strstr(buf, "000000000047030000100000df001800") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000046030000100000df001700") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000045030000100000df001600") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000044030000100000df001500") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000043030000100000df001400") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000042030000100000df001300") != NULL);

    // 校验clos端口必须都在
    for (int i = 1; i <= 8; i++) {
        char port[32] = {0};
        sprintf_s(port, sizeof(port), "0/%d", i);
        EXPECT_TRUE(strstr(buf, port) != NULL);
    }

    // 校验mesh层net type正确
    EXPECT_TRUE(strstr(buf, "TOPO_FILE_DESC") != NULL);
    // 校验clos层net type正确
    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_server_uboe)
{
    /*
    模拟有UBOE机型， 输入有UBOE机型的配置，且已配置UBOE IP地址
    预期正常输出，带UBOE IP地址
     */
    unsigned int mainboard_id = 0x27;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_server_with_uboe(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);
    // 校验UBOE IP
    EXPECT_TRUE(strstr(buf, "10.10.20.2") != NULL);
    free(buf);
}

// 解析350L rootinfo JSON并按拆层结构断言: level0=mesh(实例名带mesh组号), level1=clos
static void Assert350LSplitLayerStructure(const char* buf, const char* expectedLevel0InstanceId)
{
    nlohmann::json rootinfo = nlohmann::json::parse(buf);
    // topo_file_path必须指向350L专属拓扑文件(mainboard 0x44的唯一投影)
    EXPECT_NE(rootinfo["topo_file_path"].get<std::string>().find("atlas_850_3.json"), std::string::npos);
    ASSERT_EQ(rootinfo["rank_count"].get<int>(), 1);
    ASSERT_FALSE(rootinfo["rank_list"].empty());
    const auto& levelList = rootinfo["rank_list"][0]["level_list"];
    // level0(mesh)+level1(clos)必须存在; RoCE层(level3)依赖真实XML, UT环境不保证生成
    ASSERT_GE(levelList.size(), 2);

    // 按net_layer索引层级, 屏蔽RoCE层存在与否带来的顺序差异
    std::map<int, const nlohmann::json*> layers;
    for (const auto& level : levelList) {
        layers[level["net_layer"].get<int>()] = &level;
    }
    ASSERT_TRUE(layers.count(0) > 0);
    ASSERT_TRUE(layers.count(1) > 0);

    // level0: mesh层, netType为TOPO_FILE_DESC, 实例名为 server MAC 前缀 + mesh组号(npu_id=0 -> _mesh0)
    const nlohmann::json& level0 = *layers[0];
    EXPECT_EQ(level0["net_type"].get<std::string>(), "TOPO_FILE_DESC");
    EXPECT_EQ(level0["net_instance_id"].get<std::string>(), expectedLevel0InstanceId);
    // mesh EID在level0的地址列表中
    const std::string level0Addrs = level0["rank_addr_list"].dump();
    EXPECT_NE(level0Addrs.find("000000000f40030000100000df0088f8"), std::string::npos);
    EXPECT_NE(level0Addrs.find("000000000f42030000100000df0098f8"), std::string::npos);
    EXPECT_NE(level0Addrs.find("000000000f41030000100000df0090f8"), std::string::npos);

    // level1: clos层, netType为CLOS, CLOS EID在level1的地址列表中而非level0
    const nlohmann::json& level1 = *layers[1];
    EXPECT_EQ(level1["net_type"].get<std::string>(), "CLOS");
    const std::string level1Addrs = level1["rank_addr_list"].dump();
    EXPECT_NE(level1Addrs.find("000000000f7f020000100000df00d9f8"), std::string::npos);
    EXPECT_EQ(level0Addrs.find("000000000f7f020000100000df00d9f8"), std::string::npos);

    // 350L按mesh组拆分level0实例, 与level1的OS级实例ID不同
    EXPECT_NE(level0["net_instance_id"].get<std::string>(), level1["net_instance_id"].get<std::string>());
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_350L)
{
    /*
    打桩350L机型, 预期正常输出: level0为按mesh组划分实例的mesh层, level1为clos层
     */
    // 安装一张固定 MAC 的 UP 以太口，level0 实例名应以该 MAC 为前缀
    const unsigned char fixedMac[6] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55};
    const IfaddrNodeDesc nicList[] = {PacketNode("eth0", IFF_UP, ARPHRD_ETHER, fixedMac)};
    struct ifaddrs* nicChain = NULL;
    BuildIfaddrsFromLinks(&nicChain, nicList, 1);
    UtSetGetifaddrsResult(nicChain);
    /* RAII 守卫：无论用例从哪条路径退出（断言失败、JSON 解析抛异常），都复位桩并释放链表，
       避免假网卡残留污染后续用例 */
    struct NicGuard {
        struct ifaddrs* chain;
        ~NicGuard()
        {
            UtSetGetifaddrsResult(NULL);
            UtFreeIfaddrsChain(chain);
        }
    } nicGuard = {nicChain};

    unsigned int mainboard_id = 0x44;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    memset_s(&ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000f44020000100000df00a8f8", ueList.ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("000000000f7f020000100000df00d9f8", ueList.ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("000000000f47020000100000df00c0f8", ueList.ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("000000000f46020000100000df00b8f8", ueList.ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("000000000f45020000100000df00b0f8", ueList.ueList[0].eidList[4].eid.raw);
    ueList.ueList[0].eidNum = 5;

    hex32_to_bin16("000000000f40030000100000df0088f8", ueList.ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("000000000f7f030000100000df00d8f8", ueList.ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000f42030000100000df0098f8", ueList.ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000f41030000100000df0090f8", ueList.ueList[1].eidList[3].eid.raw);
    ueList.ueList[1].eidNum = 4;
    ueList.ueNum = 2;

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    std::unique_ptr<char, decltype(&free)> buf((char*)malloc(bufSize), free);
    memset_s(buf.get(), bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf.get(), &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf.get());

    // 按350L拆层结构逐层断言: level0/level1的netType、实例名与EID归属
    Assert350LSplitLayerStructure(buf.get(), "001122334455_mesh0");
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_ubx2)
{
    /*
    打桩UBX机型, 预期正常输出, 输出的0层地址中包含一个mesh组网和一个clos组网
     */
    unsigned int mainboard_id = 0x44;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    memset_s(&ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000f44020000100000df00a8f8", ueList.ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("000000000f7f020000100000df00d9f8", ueList.ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("000000000f47020000100000df00c0f8", ueList.ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("000000000f46020000100000df00b8f8", ueList.ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("000000000f45020000100000df00b0f8", ueList.ueList[0].eidList[4].eid.raw);
    ueList.ueList[0].eidNum = 5;

    hex32_to_bin16("000000000f40030000100000df0088f8", ueList.ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("000000000f7f030000100000df00d8f8", ueList.ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000f42030000100000df0098f8", ueList.ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000f41030000100000df0090f8", ueList.ueList[1].eidList[3].eid.raw);
    ueList.ueList[1].eidNum = 4;
    ueList.ueNum = 2;

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 4; // UBX的superpod type 为4

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 4096;
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    // 校验mesh部分
    EXPECT_TRUE(strstr(buf, "000000000f40030000100000df0088f8") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000f42030000100000df0098f8") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000f41030000100000df0090f8") != NULL);
    //  校验CLOS地址
    EXPECT_TRUE(strstr(buf, "000000000f7f020000100000df00d9f8") != NULL);

    // 校验mesh层net type正确
    EXPECT_TRUE(strstr(buf, "TOPO_FILE_DESC") != NULL);
    // 校验clos层net type正确
    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_server_uboe_16fm)
{
    /*
    模拟有UBOE机型， 输入有UBOE机型的配置，且已配置UBOE IP地址
    预期正常输出，带UBOE IP地址
     */
    unsigned int mainboard_id = 0x27;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_server_with_uboe(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = TOPO_TYPE_SERVER_16FM;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 4096;
    size_t memSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &memSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    EXPECT_TRUE(bufSize <= memSize) << "bufSize = " << bufSize << " memSize = " << memSize;
    printf("[%s]\n", buf);

    //  跨节点MESH
    EXPECT_TRUE(strstr(buf, "000000000001030000100000df000201") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000008030000100000df000901") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000007030000100000df000801") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000006030000100000df000701") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000005030000100000df000601") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000004030000100000df000501") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000003030000100000df000401") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000002030000100000df000301") != NULL);

    //  本节点MESH
    EXPECT_TRUE(strstr(buf, "000000000041050000100000df001200") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000047050000100000df001800") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000046050000100000df001700") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000045050000100000df001600") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000044050000100000df001500") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000043050000100000df001400") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000042050000100000df001300") != NULL);

    // 校验UBOE IP
    EXPECT_TRUE(strstr(buf, "10.10.20.2") != NULL);

    // 16p fullmesh 的 mesh 层 net instance id 应为超节点级 sp_1
    EXPECT_TRUE(strstr(buf, "\"net_instance_id\": \"sp_1\"") != NULL);
    // 不应再出现服务器级 net instance id sp_1_srv_1
    EXPECT_TRUE(strstr(buf, "\"net_instance_id\": \"sp_1_srv_1\"") == NULL);

    free(buf);
}

void mock_uelist_for_pod_flex(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000000020000100000df000101", ueList->ueList[0].eidList[0].eid.raw);
    ueList->ueList[0].eidNum = 1;
    hex32_to_bin16("0000000000080a8000100000df001101", ueList->ueList[1].eidList[0].eid.raw);
    ueList->ueList[1].eidNum = 1;
    hex32_to_bin16("000000000001040000100000df001200", ueList->ueList[2].eidList[0].eid.raw);
    hex32_to_bin16("00000000003f040000100000df001b00", ueList->ueList[2].eidList[1].eid.raw);
    hex32_to_bin16("000000000007040000100000df001800", ueList->ueList[2].eidList[2].eid.raw);
    hex32_to_bin16("000000000006040000100000df001700", ueList->ueList[2].eidList[3].eid.raw);
    hex32_to_bin16("000000000005040000100000df001600", ueList->ueList[2].eidList[4].eid.raw);
    hex32_to_bin16("000000000004040000100000df001500", ueList->ueList[2].eidList[5].eid.raw);
    hex32_to_bin16("000000000003040000100000df001400", ueList->ueList[2].eidList[6].eid.raw);
    hex32_to_bin16("000000000002040000100000df001300", ueList->ueList[2].eidList[7].eid.raw);
    ueList->ueList[2].eidNum = 8;
    hex32_to_bin16("000000000040020000100000df001200", ueList->ueList[3].eidList[0].eid.raw);
    hex32_to_bin16("00000000007f020000100000df001b00", ueList->ueList[3].eidList[1].eid.raw);
    hex32_to_bin16("000000000047020000100000df001800", ueList->ueList[3].eidList[2].eid.raw);
    hex32_to_bin16("000000000046020000100000df001800", ueList->ueList[3].eidList[3].eid.raw);
    hex32_to_bin16("000000000045020000100000df001700", ueList->ueList[3].eidList[4].eid.raw);
    hex32_to_bin16("000000000044020000100000df001600", ueList->ueList[3].eidList[5].eid.raw);
    hex32_to_bin16("000000000043020000100000df001500", ueList->ueList[3].eidList[6].eid.raw);
    hex32_to_bin16("000000000042020000100000df001400", ueList->ueList[3].eidList[7].eid.raw);
    hex32_to_bin16("000000000041020000100000df001300", ueList->ueList[3].eidList[8].eid.raw);
    ueList->ueList[3].eidNum = 9;
    ueList->ueNum = 4;
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_pod_flex)
{
    /*
    打桩Atlas 950 SuperPoD Flex机型
    预期正常输出，带UBG地址
    */
    unsigned int mainboard_id = 0x2f;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_pod_flex(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t memSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &memSize), 0);
    size_t bufSize = 4096;
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(9, buf, &bufSize);
    EXPECT_TRUE(bufSize <= memSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    EXPECT_TRUE(strstr(buf, "sp_1_srv_1_board1") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000001040000100000df001200") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000007040000100000df001800") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000006040000100000df001700") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000005040000100000df001600") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000004040000100000df001500") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000003040000100000df001400") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000002040000100000df001300") != NULL);

    EXPECT_TRUE(strstr(buf, "00000000007f020000100000df001b00") != NULL);

    // 校验UBG EID
    EXPECT_TRUE(strstr(buf, "0000000000080a8000100000df001101") != NULL);

    free(buf);
}

void mock_uelist_for_pod_server_550_100(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000f40020000100000df07b1f9", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("000000000f7f020000100000df07bbf9", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("000000000f47020000100000df07b8f9", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("000000000f46020000100000df07b7f9", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("000000000f45020000100000df07b6f9", ueList->ueList[0].eidList[4].eid.raw);
    hex32_to_bin16("000000000f44020000100000df07b5f9", ueList->ueList[0].eidList[5].eid.raw);
    hex32_to_bin16("000000000f43020000100000df07b4f9", ueList->ueList[0].eidList[6].eid.raw);
    hex32_to_bin16("000000000f42020000100000df07b3f9", ueList->ueList[0].eidList[7].eid.raw);
    hex32_to_bin16("000000000f41020000100000df07b2f9", ueList->ueList[0].eidList[8].eid.raw);
    ueList->ueList[0].eidNum = 9;
    ueList->ueNum = 1;
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_serv_550EL_100)
{
    /*
    打桩Atlas 550EL
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_SERVER_550EL_100;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_pod_server_550_100(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t memSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &memSize), 0);
    size_t bufSize = 4096;
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_TRUE(bufSize <= memSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);
    EXPECT_TRUE(strstr(buf, "000000000f7f020000100000df07bbf9") != NULL);
    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_serv_550el_100_2)
{
    /*
    打桩550EL_100_2
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_SERVER_550EL_100_2;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_pod_server_550_100(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t memSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &memSize), 0);
    size_t bufSize = 4096;
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_TRUE(bufSize <= memSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);
    /* 与550EL_100共用NetInfo条目与拓扑文件：topo_file_path必须指向atlas_550EL_100.json */
    EXPECT_TRUE(strstr(buf, "atlas_550EL_100.json") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000f7f020000100000df07bbf9") != NULL);
    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_topo_file_path_for_serv_550el_100_2)
{
    /*
    打桩550EL_100_2, 直接调用TopoAddrInfoGetTopoFilePath, 断言返回的topo文件路径
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_SERVER_550EL_100_2;
    char drv_path[256] = "/usr/local/Ascend2";

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    char topoFilePath[256] = {0};
    int ret = TopoAddrInfoGetTopoFilePath(0, topoFilePath, sizeof(topoFilePath));
    EXPECT_EQ(ret, 0);
    EXPECT_STREQ(topoFilePath, "/usr/local/Ascend2/driver/topo/950/atlas_550EL_100.json");
}

void mock_uelist_for_pod_server_550_200(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000f04020000100000df07a5f9", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("000000000f3f020000100000df07abf9", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("000000000f07020000100000df07a8f9", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("000000000f06020000100000df07a7f9", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("000000000f05020000100000df07a6f9", ueList->ueList[0].eidList[4].eid.raw);
    ueList->ueList[0].eidNum = 5;
    hex32_to_bin16("000000000f40020000100000df07b1f9", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("000000000f7f020000100000df07bbf9", ueList->ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000f47020000100000df07b8f9", ueList->ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000f46020000100000df07b7f9", ueList->ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("000000000f45020000100000df07b6f9", ueList->ueList[1].eidList[4].eid.raw);
    hex32_to_bin16("000000000f44020000100000df07b5f9", ueList->ueList[1].eidList[5].eid.raw);
    hex32_to_bin16("000000000f43020000100000df07b4f9", ueList->ueList[1].eidList[6].eid.raw);
    hex32_to_bin16("000000000f42020000100000df07b3f9", ueList->ueList[1].eidList[7].eid.raw);
    hex32_to_bin16("000000000f41020000100000df07b2f9", ueList->ueList[1].eidList[8].eid.raw);
    ueList->ueList[1].eidNum = 9;
    ueList->ueNum = 2;
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_serv_550EL_200)
{
    /*
    打桩Atlas 550EL
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_SERVER_550EL_200;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_pod_server_550_200(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 4096;
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);
    EXPECT_TRUE(strstr(buf, "000000000f3f020000100000df07abf9") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000f7f020000100000df07bbf9") != NULL);
    free(buf);
}

/**
 * @brief 验证 PassThrough 中 fread 短读时返回错误
 */
TEST_F(TopoAddrInfoTest, Ut_PassThrough_FreadShortRead)
{
    g_fileMock.passthrough_enable = 1;
    g_fileMock.tmpfile_content = "0123456789abcdefghij";
    g_fileMock.fread_short_read = 10; /* 文件 20 字节，fread 仅返回 10，构造短读 */

    /* PassThrough 失败后 TopoAddrInfoGet 回退到 mainboard_id 路径，mock 失败使其快速返回 */
    unsigned int m = 0;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(-1));

    char buf[4096];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = sizeof(buf);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_NE(ret, 0);
    EXPECT_TRUE(UtLogContains("short read")) << "应输出 short read 错误日志";
}

/**
 * @brief 验证 PassThrough 中 fstat 失败时返回错误
 */
TEST_F(TopoAddrInfoTest, Ut_PassThrough_FstatFail)
{
    g_fileMock.passthrough_enable = 1;
    g_fileMock.tmpfile_content = "any_content";
    g_fileMock.fstat_fail = 1;

    /* PassThrough 失败后 TopoAddrInfoGet 回退到 mainboard_id 路径，mock 失败使其快速返回 */
    unsigned int m = 0;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(-1));

    char buf[4096];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = sizeof(buf);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_NE(ret, 0);
    EXPECT_TRUE(UtLogContains("failed to fstat")) << "应输出 fstat 失败日志";
}

/**
 * @brief 验证 PassThrough 成功路径回填文件内容并释放 FILE*
 */
TEST_F(TopoAddrInfoTest, Ut_PassThrough_Success)
{
    const char* content = "0123456789abcdefghij"; /* 20 字节 */
    g_fileMock.passthrough_enable = 1;
    g_fileMock.tmpfile_content = content;

    char buf[4096];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = sizeof(buf);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);

    EXPECT_EQ(ret, 0);
    EXPECT_EQ(bufSize, strlen(content));
    EXPECT_STREQ(buf, content);
    EXPECT_EQ(g_fileMock.mock_fclose_cnt, 1) << "成功路径必须 fclose，否则 FILE* 泄漏";
}

/**
 * @brief 验证 PassThrough 的文件大小判定边界：文件大小恰好等于 bufSize 时仍成功
 */
TEST_F(TopoAddrInfoTest, Ut_PassThrough_FileSizeEqualsBufSize)
{
    const char* content = "0123456789abcdefghij";
    g_fileMock.passthrough_enable = 1;
    g_fileMock.tmpfile_content = content;

    char buf[4096];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = strlen(content);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);

    EXPECT_EQ(ret, 0);
    EXPECT_EQ(bufSize, strlen(content));
    EXPECT_EQ(g_fileMock.mock_fclose_cnt, 1);
}

/**
 * @brief 验证 PassThrough 的文件大小判定边界：文件大小超出 bufSize 时报错并释放 FILE*
 */
TEST_F(TopoAddrInfoTest, Ut_PassThrough_FileSizeExceedsBufSize)
{
    g_fileMock.passthrough_enable = 1;
    g_fileMock.tmpfile_content = "0123456789abcdefghij"; /* 20 字节 */

    /* PassThrough 失败后 TopoAddrInfoGet 回退到 mainboard_id 路径，mock 失败使其快速返回 */
    unsigned int m = 0;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(-1));

    char buf[4];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = sizeof(buf);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);

    EXPECT_NE(ret, 0);
    EXPECT_TRUE(UtLogContains("exceeds buffer size")) << "应输出文件超限错误日志";
    EXPECT_EQ(g_fileMock.mock_fclose_cnt, 1);
}

/**
 * @brief 验证 mainboard_id 未命中时 TopoAddrInfoGet 返回 -1 并输出 WARN
 */
TEST_F(TopoAddrInfoTest, Ut_TopoAddrInfoGet_MainboardIdNotFound)
{
    /* 0xFF 不在 g_get_rootinfo_func_table 中 */
    unsigned int m = 0xFF;
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(0));

    char buf[4096];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = sizeof(buf);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, -1);
    EXPECT_TRUE(UtLogContains("no get_rootinfo func")) << "未命中应输出 WARN 日志";
}

/**
 * @brief 验证 get_rootinfo 函数失败时 TopoAddrInfoGet 返回错误并输出 ERR
 */
TEST_F(TopoAddrInfoTest, Ut_TopoAddrInfoGet_GetRootinfoFail)
{
    unsigned int m = MAIN_BOARD_ID_CARD_2PMESH;
    char drv_path[256] = "/usr/local/Ascend2";
    dcmi_urma_eid_info_t eidList[MAX_EID_NUM];
    hex32_to_bin16("000000000000000000100000dfdf0020", eidList[0].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0028", eidList[1].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0030", eidList[2].eid.raw);
    hex32_to_bin16("000000000000000000100000dfdf0051", eidList[3].eid.raw);
    size_t eidNum = 4;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&m)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(hal_get_eid_list_by_phy_id)
        .stubs()
        .with(mockcpp::any(), outBoundP(eidList, eidNum * sizeof(dcmi_urma_eid_info_t)), outBoundP(&eidNum))
        .will(returnValue(0));

    /* strcpy_s stub 恒返 0，注入失败返回值使 GetCardRankInfo 写入 rootinfo 失败 */
    MOCKER(strcpy_s).stubs().will(returnValue(1));

    char buf[4096];
    memset(buf, 0, sizeof(buf));
    size_t bufSize = sizeof(buf);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_NE(ret, 0);
    EXPECT_TRUE(UtLogContains("get_rootinfo func failed")) << "应输出 get_rootinfo 函数失败 ERR 日志";
}

/**
 * @brief 验证 TopoLogInit 多线程并发调用不崩溃（pthread_mutex 保证线程安全）
 */
TEST_F(TopoAddrInfoTest, Ut_TopoLogInit_ConcurrentSafe)
{
    /* 置空函数指针以触发首次初始化：SetUp 的预设值会使所有线程
     * 在判空检查处早退，测不到锁内 dlopen/dlsym 的初始化竞争 */
    g_topo_DlogRecord = NULL;
    g_topo_CheckLogLevel = NULL;

    /* TopoLogInit 内部 dlopen 真实 libunified_dlog.so，结果不可控，
     * 只验证并发调用无数据竞争 */
    constexpr int threadNum = 16;
    std::vector<std::thread> ts;
    std::vector<int> results(threadNum, 0);
    for (int i = 0; i < threadNum; i++) {
        ts.emplace_back([&results, i] {
            TopoLogInit();
            results[i] = 1;
        });
    }
    for (int i = 0; i < threadNum; i++) {
        ts[i].join();
        EXPECT_EQ(results[i], 1) << "线程 " << i << " 应正常完成";
    }
    /* dlopen 成败不影响两个函数指针的赋值一致性 */
    bool dlogNull = (g_topo_DlogRecord == NULL);
    bool chkNull = (g_topo_CheckLogLevel == NULL);
    EXPECT_EQ(dlogNull, chkNull) << "两个函数指针应保持一致（同为 NULL 或同非 NULL）";
}

TEST_F(TopoAddrInfoTest, ut_init)
{
    int ret = load_dcmi();
    EXPECT_TRUE(ret == 0); // check already initialized
    EXPECT_TRUE(ret == 0); // test init
    MOCKER(hal_dlopen).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(mock_dlopen));
    MOCKER(hal_dlsym).stubs().with(mockcpp::any(), mockcpp::any()).will(invoke(mock_dlsym));
    reinit();
    ret = load_dcmi();
    EXPECT_TRUE(ret == 0);
}

/*
 * 验证GetUBEntityByFilter能够选中正确的UB Entity
 */
TEST_F(TopoAddrInfoTest, test_ub_entity_filter)
{
    UEList ueList;
    memset_s(&ueList, sizeof(UEList), 0x00, sizeof(UEList));
    hex32_to_bin16("000000000000020000100000df000101", ueList.ueList[0].eidList[0].eid.raw);
    ueList.ueList[0].eidNum = 1;
    // 定义一个iodie = 0  UE ID对应位置为a的UB_RTP EID,  由于是RTP，不应被选中
    hex32_to_bin16("0000000000080a8000100000df001101", ueList.ueList[1].eidList[0].eid.raw);
    ueList.ueList[1].eidNum = 1;
    // 定义一个iodie = 0  UE ID=4 的EID。 预期这个UB Entity被选中
    hex32_to_bin16("000000000001040000100000df001200", ueList.ueList[2].eidList[0].eid.raw);
    ueList.ueList[2].eidNum = 1;
    hex32_to_bin16("000000000000020000100000df001200", ueList.ueList[3].eidList[0].eid.raw);
    ueList.ueList[3].eidNum = 1;
    ueList.ueNum = 4;

    // 过滤iodie 0， 最大UE ID的UB entity， 类型为mesh, 预期过滤到ueList中下标为2的ub entity
    const UBEntity* ue = GetUBEntityByFilter(&ueList, 0, MAX_UE_ID, UE_TYPE_MESH);
    EXPECT_EQ(ue, &ueList.ueList[2]);
}

void mock_uelist_for_server_650e_4p(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    // die0 的 mesh 实体：1 个 pg EID + 6 个业务口 EID（FM 口 3~8）
    hex32_to_bin16("00000000003f030000100000df000b01", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("000000000008030000100000df000901", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("000000000007030000100000df000801", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("000000000006030000100000df000701", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("000000000005030000100000df000601", ueList->ueList[0].eidList[4].eid.raw);
    hex32_to_bin16("000000000004030000100000df000501", ueList->ueList[0].eidList[5].eid.raw);
    hex32_to_bin16("000000000003030000100000df000401", ueList->ueList[0].eidList[6].eid.raw);
    ueList->ueList[0].eidNum = 7;
    // die1 的 mesh 实体：1 个 pg EID + 6 个业务口 EID（FM 口 2~7）
    hex32_to_bin16("00000000007f050000100000df001b00", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("000000000047050000100000df001800", ueList->ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("000000000046050000100000df001700", ueList->ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("000000000045050000100000df001600", ueList->ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("000000000044050000100000df001500", ueList->ueList[1].eidList[4].eid.raw);
    hex32_to_bin16("000000000043050000100000df001400", ueList->ueList[1].eidList[5].eid.raw);
    hex32_to_bin16("000000000042050000100000df001300", ueList->ueList[1].eidList[6].eid.raw);
    ueList->ueList[1].eidNum = 7;
    // UBOE 参数面实体（UDie1 port8）：单 EID 单 IP（备份+并用聚合，同交换机）
    hex32_to_bin16("0000000000ff0ac0000000000a140200", ueList->ueList[2].eidList[0].eid.raw);
    ueList->ueList[2].eidNum = 1;
    ueList->ueNum = 3;
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_server_650e_4p)
{
    /*
    模拟650E四模组一体机（0x33）：机内4P mesh双die + UBOE参数面，无超平面
    输入双die的mesh实体（各1 pg + 6业务口）和单EID的UBOE实体
    预期：mesh层每个die输出1条PG地址并挂全部6个物理口、物理口EID不单独出现、plane_0/plane_1分组、
    UBOE层一条IP、RoCE层无配置时跳过
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_SERVER_650E_4P; // 650E四模组一体机
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_server_650e_4p(&ueList);

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    // 校验die0的mesh地址：PG EID作为唯一地址，6个物理口挂在ports中
    EXPECT_TRUE(strstr(buf, "00000000003f030000100000df000b01") != NULL);
    EXPECT_TRUE(strstr(buf, "\"ports\": [\"0/8\",\"0/7\",\"0/6\",\"0/5\",\"0/4\",\"0/3\"]") != NULL);
    // 物理口EID不再单独作为addr出现
    EXPECT_TRUE(strstr(buf, "000000000008030000100000df000901") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000007030000100000df000801") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000006030000100000df000701") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000005030000100000df000601") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000004030000100000df000501") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000003030000100000df000401") == NULL);
    // 校验die1的mesh地址：PG EID作为唯一地址，6个物理口挂在ports中
    EXPECT_TRUE(strstr(buf, "00000000007f050000100000df001b00") != NULL);
    EXPECT_TRUE(strstr(buf, "\"ports\": [\"1/7\",\"1/6\",\"1/5\",\"1/4\",\"1/3\",\"1/2\"]") != NULL);
    EXPECT_TRUE(strstr(buf, "000000000047050000100000df001800") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000046050000100000df001700") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000045050000100000df001600") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000044050000100000df001500") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000043050000100000df001400") == NULL);
    EXPECT_TRUE(strstr(buf, "000000000042050000100000df001300") == NULL);

    // 校验双die的plane分组
    EXPECT_TRUE(strstr(buf, "plane_0") != NULL);
    EXPECT_TRUE(strstr(buf, "plane_1") != NULL);

    // 校验UBOE参数面：一条IP + 端口标注1/8 + plane_uboe
    EXPECT_TRUE(strstr(buf, "10.10.20.2") != NULL);
    EXPECT_TRUE(strstr(buf, "1/8") != NULL);
    EXPECT_TRUE(strstr(buf, "plane_uboe") != NULL);

    // 校验mesh层net type正确
    EXPECT_TRUE(strstr(buf, "TOPO_FILE_DESC") != NULL);
    // 校验出框层群名为cluster
    EXPECT_TRUE(strstr(buf, "cluster") != NULL);
    // 校验650E的图纸路径
    EXPECT_TRUE(strstr(buf, "atlas_650E.json") != NULL);

    free(buf);
}

class GetServerIdTest : public TopoAddrInfoTest {
protected:
    virtual void TearDown()
    {
        UtFreeIfaddrsChain(ifaddrsHead_);
        ifaddrsHead_ = NULL;
        UtSetGetifaddrsResult(NULL);
        UtSetGetifaddrsFail(false);
        UtSetSprintfFail(false);
        TopoAddrInfoTest::TearDown();
    }

    void Install(const IfaddrNodeDesc* list, int n)
    {
        BuildIfaddrsFromLinks(&ifaddrsHead_, list, n);
        UtSetGetifaddrsResult(ifaddrsHead_);
    }

    struct ifaddrs* ifaddrsHead_ = NULL;
};

/* 场景：一张 UP 的以太网卡未配置 IPv4 地址，链中只有它的 AF_PACKET 条目和 IPv6 链路本地地址条目。
   预期：get_server_id 返回 0，输出该网卡 MAC 的大写十六进制串，日志记录选中的网卡名与 server_id。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SelectsEthernetWithoutIpv4)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x00, 0x11, 0x22, 0x33, 0x44, 0x55}),
        Ipv6Node("eth0", IFF_UP, "fe80::1"),
    };
    Install(list, 2);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "001122334455");
    EXPECT_TRUE(UtLogContains("select interface eth0"));
    EXPECT_TRUE(UtLogContains("server_id=001122334455"));
}

/* 场景：仅回环口 lo，状态 UP、链路类型为 ARPHRD_LOOPBACK、MAC 全零。
   预期：get_server_id 返回 -1，日志提示无可用以太口，AF_PACKET 网卡计数为 1。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SkipsLoopback)
{
    IfaddrNodeDesc list[] = {
        PacketNode("lo", IFF_UP | IFF_LOOPBACK, ARPHRD_LOOPBACK, {0, 0, 0, 0, 0, 0}),
    };
    Install(list, 1);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), -1);
    EXPECT_STREQ(serverId, "");
    EXPECT_TRUE(UtLogContains("no ethernet interface found"));
    EXPECT_TRUE(UtLogContains("packet_if_num=1"));
    EXPECT_FALSE(UtLogContains("all-zero mac"));
}

/* 场景：前一张 UP 的以太网卡 MAC 全零，后一张 MAC 正常。
   预期：get_server_id 跳过全零 MAC，返回后一张网卡的 MAC。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SkipsZeroMac)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0, 0, 0, 0, 0, 0}),
        PacketNode("eth1", IFF_UP, ARPHRD_ETHER, {0x00, 0x11, 0x22, 0x33, 0x44, 0x55}),
    };
    Install(list, 2);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "001122334455");
    EXPECT_TRUE(UtLogContains("skip interface eth0 with all-zero mac"));
    EXPECT_TRUE(UtLogContains("select interface eth1"));
}

/* 场景：只有一张 UP 的以太网卡且 MAC 全零。
   预期：get_server_id 返回 -1，并记录该网卡 MAC 全零。 */
TEST_F(GetServerIdTest, Ut_GetServerId_OnlyZeroMac)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0, 0, 0, 0, 0, 0}),
    };
    Install(list, 1);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), -1);
    EXPECT_STREQ(serverId, "");
    EXPECT_TRUE(UtLogContains("skip interface eth0 with all-zero mac"));
    EXPECT_TRUE(UtLogContains("no ethernet interface found"));
    EXPECT_TRUE(UtLogContains("packet_if_num=1"));
}

/* 场景：一张 UP 的以太网卡 MAC 前 5 个字节为 0、最后一个字节非 0。
   预期：get_server_id 不将其判为全零，返回该网卡 MAC 的十六进制串。 */
TEST_F(GetServerIdTest, Ut_GetServerId_AcceptsMacWithLastByteOnly)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0, 0, 0, 0, 0, 0x01}),
    };
    Install(list, 1);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "000000000001");
    EXPECT_FALSE(UtLogContains("all-zero mac"));
}

/* 场景：本地管理 MAC 的网卡在前，全球唯一 MAC 的网卡在后。
   预期：get_server_id 跳过前者，返回后者 MAC 的十六进制串。 */
TEST_F(GetServerIdTest, Ut_GetServerId_PrefersGloballyAdministeredMac)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x02, 0x11, 0x22, 0x33, 0x44, 0x55}),
        PacketNode("eth1", IFF_UP, ARPHRD_ETHER, {0x00, 0x11, 0x22, 0x33, 0x44, 0x66}),
    };
    Install(list, 2);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "001122334466");
    EXPECT_TRUE(UtLogContains("select interface eth1"));
    EXPECT_FALSE(UtLogContains("no globally administered mac found"));
}

/* 场景：只有本地管理 MAC 的网卡。
   预期：get_server_id 兜底选择该网卡，返回其 MAC 的十六进制串。 */
TEST_F(GetServerIdTest, Ut_GetServerId_FallsBackToLocalMac)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x02, 0x11, 0x22, 0x33, 0x44, 0x55}),
    };
    Install(list, 1);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "021122334455");
    EXPECT_TRUE(UtLogContains("select interface eth0"));
    EXPECT_TRUE(UtLogContains("no globally administered mac found, fallback to interface eth0"));
}

/* 场景：两张以太网卡，前一张未启用、后一张 UP，MAC 均为全球唯一。
   预期：get_server_id 不因接口未启用而跳过，返回前一张网卡的 MAC。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SelectsDownEthernet)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", 0, ARPHRD_ETHER, {0x00, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA}),
        PacketNode("eth1", IFF_UP, ARPHRD_ETHER, {0x00, 0xBB, 0xBB, 0xBB, 0xBB, 0xBB}),
    };
    Install(list, 2);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "00AAAAAAAAAA");
    EXPECT_TRUE(UtLogContains("select interface eth0"));
}

/* 场景：一张 UP 的 InfiniBand 网卡在前，一张 UP 的以太网卡在后。
   预期：get_server_id 跳过非以太网卡，返回以太网卡的 MAC，日志记录选中的网卡名。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SkipsNonEtherLink)
{
    IfaddrNodeDesc list[] = {
        PacketNode("ib0", IFF_UP, ARPHRD_INFINIBAND, {0x11, 0x11, 0x11, 0x11, 0x11, 0x11}),
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x00, 0x11, 0x22, 0x33, 0x44, 0x55}),
    };
    Install(list, 2);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "001122334455");
    EXPECT_TRUE(UtLogContains("select interface eth0"));
}

/* 场景：getifaddrs 系统调用失败。
   预期：get_server_id 返回 -1，日志提示 getifaddrs 失败。 */
TEST_F(GetServerIdTest, Ut_GetServerId_GetifaddrsFail)
{
    UtSetGetifaddrsFail(true);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), -1);
    EXPECT_STREQ(serverId, "");
    EXPECT_TRUE(UtLogContains("getifaddrs failed"));
}

/* 场景：getifaddrs 成功但没有任何网卡条目。
   预期：get_server_id 返回 -1，日志提示无可用以太口，AF_PACKET 网卡计数为 0。 */
TEST_F(GetServerIdTest, Ut_GetServerId_NoPacketInterface)
{
    UtSetGetifaddrsResult(NULL);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), -1);
    EXPECT_STREQ(serverId, "");
    EXPECT_TRUE(UtLogContains("no ethernet interface found"));
    EXPECT_TRUE(UtLogContains("packet_if_num=0"));
}

/* 场景：同一张网卡的 IPv4、IPv6 地址条目排在 AF_PACKET 条目之前。
   预期：get_server_id 跳过 sa_family 不是 AF_PACKET 的条目，取到以太网卡 MAC。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SkipsIpAddressEntries)
{
    IfaddrNodeDesc list[] = {
        Ipv4Node("eth0", IFF_UP, "192.168.1.10"),
        Ipv6Node("eth0", IFF_UP, "fe80::1"),
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x00, 0x11, 0x22, 0x33, 0x44, 0x55}),
    };
    Install(list, 3);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "001122334455");
    EXPECT_TRUE(UtLogContains("select interface eth0"));
}

/* 场景：链首节点的 ifa_addr 为 NULL，其后是 UP 的以太网卡。
   预期：get_server_id 跳过空地址节点，取到以太网卡 MAC。 */
TEST_F(GetServerIdTest, Ut_GetServerId_SkipsNullAddrEntry)
{
    IfaddrNodeDesc list[] = {
        NullAddrNode("eth0", IFF_UP),
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC}),
    };
    Install(list, 2);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), 0);
    EXPECT_STREQ(serverId, "123456789ABC");
}

/* 场景：选到 UP 的以太网卡，但 sprintf_s 格式化失败。
   预期：get_server_id 返回 -1，日志提示格式化失败并带上缓冲区长度。 */
TEST_F(GetServerIdTest, Ut_GetServerId_FormatMacFail)
{
    IfaddrNodeDesc list[] = {
        PacketNode("eth0", IFF_UP, ARPHRD_ETHER, {0x00, 0x11, 0x22, 0x33, 0x44, 0x55}),
    };
    Install(list, 1);
    UtSetSprintfFail(true);

    char serverId[32] = {0};
    EXPECT_EQ(get_server_id(serverId, sizeof(serverId)), -1);
    EXPECT_TRUE(UtLogContains("format mac address failed"));
    EXPECT_TRUE(UtLogContains("len=32"));
}

/* A6 带 RoCE + UBG 机型的 UEList mock：两个 CLOS 实体 + 一个 UBG 实体 */
static void mock_uelist_for_a6_server_roce_ubg(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    // die0 FE2：portgroup EID + 偶数端口 0~18
    hex32_to_bin16("00000000003f02000000000000000000", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("00000000000002000000000000000000", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("00000000000202000000000000000000", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("00000000000402000000000000000000", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("00000000000602000000000000000000", ueList->ueList[0].eidList[4].eid.raw);
    hex32_to_bin16("00000000000802000000000000000000", ueList->ueList[0].eidList[5].eid.raw);
    hex32_to_bin16("00000000000a02000000000000000000", ueList->ueList[0].eidList[6].eid.raw);
    hex32_to_bin16("00000000000c02000000000000000000", ueList->ueList[0].eidList[7].eid.raw);
    hex32_to_bin16("00000000000e02000000000000000000", ueList->ueList[0].eidList[8].eid.raw);
    hex32_to_bin16("00000000001002000000000000000000", ueList->ueList[0].eidList[9].eid.raw);
    hex32_to_bin16("00000000001202000000000000000000", ueList->ueList[0].eidList[10].eid.raw);
    ueList->ueList[0].eidNum = 11;

    // die1 FE3：portgroup EID + 偶数端口 8~14
    hex32_to_bin16("00000000007f03000000000000000000", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000004803000000000000000000", ueList->ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("00000000004a03000000000000000000", ueList->ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("00000000004c03000000000000000000", ueList->ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("00000000004e03000000000000000000", ueList->ueList[1].eidList[4].eid.raw);
    ueList->ueList[1].eidNum = 5;

    // die1 FE14 UBG：硬件只上报 1 条 EID
    hex32_to_bin16("0000000000500e800000000000000000", ueList->ueList[2].eidList[0].eid.raw);
    ueList->ueList[2].eidNum = 1;
    ueList->ueNum = 3;
}

/* A6 无 RoCE 无 UBG 机型的 UEList mock：两个 CLOS 实体 */
static void mock_uelist_for_a6_server(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    // die0 FE2：portgroup EID + 偶数端口 0~18
    hex32_to_bin16("00000000003f02000000000000000000", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("00000000000002000000000000000000", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("00000000000202000000000000000000", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("00000000000402000000000000000000", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("00000000000602000000000000000000", ueList->ueList[0].eidList[4].eid.raw);
    hex32_to_bin16("00000000000802000000000000000000", ueList->ueList[0].eidList[5].eid.raw);
    hex32_to_bin16("00000000000a02000000000000000000", ueList->ueList[0].eidList[6].eid.raw);
    hex32_to_bin16("00000000000c02000000000000000000", ueList->ueList[0].eidList[7].eid.raw);
    hex32_to_bin16("00000000000e02000000000000000000", ueList->ueList[0].eidList[8].eid.raw);
    hex32_to_bin16("00000000001002000000000000000000", ueList->ueList[0].eidList[9].eid.raw);
    hex32_to_bin16("00000000001202000000000000000000", ueList->ueList[0].eidList[10].eid.raw);
    ueList->ueList[0].eidNum = 11;

    // die1 FE3：portgroup EID + 偶数端口 8~14
    hex32_to_bin16("00000000007f03000000000000000000", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000004803000000000000000000", ueList->ueList[1].eidList[1].eid.raw);
    hex32_to_bin16("00000000004a03000000000000000000", ueList->ueList[1].eidList[2].eid.raw);
    hex32_to_bin16("00000000004c03000000000000000000", ueList->ueList[1].eidList[3].eid.raw);
    hex32_to_bin16("00000000004e03000000000000000000", ueList->ueList[1].eidList[4].eid.raw);
    ueList->ueList[1].eidNum = 5;
    ueList->ueNum = 2;
}

// 解析 A6 rootinfo 并按 net_layer 索引层级, 屏蔽 RoCE 层存在与否带来的顺序差异
static std::map<int, const nlohmann::json*> IndexLayersByNetLayer(const nlohmann::json& rootinfo)
{
    std::map<int, const nlohmann::json*> layers;
    for (const auto& level : rootinfo["rank_list"][0]["level_list"]) {
        layers[level["net_layer"].get<int>()] = &level;
    }
    return layers;
}

// 断言单条 A6 CLOS 地址: EID、平面名与端口列表逐字段一致
static void AssertA6ClosAddr(
    const nlohmann::json& addr, const char* expectedAddr, const char* expectedPlane,
    const nlohmann::json& expectedPorts)
{
    EXPECT_EQ(addr["addr"].get<std::string>(), expectedAddr);
    EXPECT_EQ(addr["plane_id"].get<std::string>(), expectedPlane);
    EXPECT_EQ(addr["ports"], expectedPorts);
}

// 断言 A6 的 CLOS 层: 两个 die 各一条 portgroup 地址, ports 为硬件上报的偶数端口
static void AssertA6ClosLayer(const nlohmann::json& layer, const char* expectedInstanceId)
{
    EXPECT_EQ(layer["net_type"].get<std::string>(), "CLOS");
    EXPECT_EQ(layer["net_instance_id"].get<std::string>(), expectedInstanceId);
    const auto& addrs = layer["rank_addr_list"];
    ASSERT_EQ(addrs.size(), 2U);
    AssertA6ClosAddr(
        addrs[0], "00000000003f02000000000000000000", "plane_clos_0",
        nlohmann::json::array({"0/0", "0/2", "0/4", "0/6", "0/8", "0/10", "0/12", "0/14", "0/16", "0/18"}));
    AssertA6ClosAddr(
        addrs[1], "00000000007f03000000000000000000", "plane_clos_1",
        nlohmann::json::array({"1/8", "1/10", "1/12", "1/14"}));
}

/* A6 POD UBG 机型：die0 FE2 CLOS(0-15)，die1 FE2 CTP(0-3)、FE3 CLOS(4-11)、FE14 UBG */
static void mock_uelist_for_a6_pod_ubg(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    // die0 FE2：portgroup EID + 偶数端口 0~14
    hex32_to_bin16("00000000003f02000000000000000000", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("00000000000002000000000000000000", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("00000000000202000000000000000000", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("00000000000402000000000000000000", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("00000000000602000000000000000000", ueList->ueList[0].eidList[4].eid.raw);
    hex32_to_bin16("00000000000802000000000000000000", ueList->ueList[0].eidList[5].eid.raw);
    hex32_to_bin16("00000000000a02000000000000000000", ueList->ueList[0].eidList[6].eid.raw);
    hex32_to_bin16("00000000000c02000000000000000000", ueList->ueList[0].eidList[7].eid.raw);
    hex32_to_bin16("00000000000e02000000000000000000", ueList->ueList[0].eidList[8].eid.raw);
    ueList->ueList[0].eidNum = 9;

    // die1 FE2 CTP：偶数端口 0~2（不参与 CLOS/UBG）
    hex32_to_bin16("00000000004002000000000000000000", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000004202000000000000000000", ueList->ueList[1].eidList[1].eid.raw);
    ueList->ueList[1].eidNum = 2;

    // die1 FE3：portgroup EID + 偶数端口 4~10
    hex32_to_bin16("00000000007f03000000000000000000", ueList->ueList[2].eidList[0].eid.raw);
    hex32_to_bin16("00000000004403000000000000000000", ueList->ueList[2].eidList[1].eid.raw);
    hex32_to_bin16("00000000004603000000000000000000", ueList->ueList[2].eidList[2].eid.raw);
    hex32_to_bin16("00000000004803000000000000000000", ueList->ueList[2].eidList[3].eid.raw);
    hex32_to_bin16("00000000004a03000000000000000000", ueList->ueList[2].eidList[4].eid.raw);
    ueList->ueList[2].eidNum = 5;

    // die1 FE14 UBG：硬件只上报 1 条 EID
    hex32_to_bin16("0000000000500e800000000000000000", ueList->ueList[3].eidList[0].eid.raw);
    ueList->ueList[3].eidNum = 1;
    ueList->ueNum = 4;
}

/* A6 POD ROCE 机型：die0 FE2 CLOS(0-15)，die1 FE2 CTP(0-3)、FE3 CLOS(4-11) */
static void mock_uelist_for_a6_pod_roce(UEList* ueList)
{
    memset_s(ueList, sizeof(UEList), 0x00, sizeof(UEList));
    // die0 FE2：portgroup EID + 偶数端口 0~14
    hex32_to_bin16("00000000003f02000000000000000000", ueList->ueList[0].eidList[0].eid.raw);
    hex32_to_bin16("00000000000002000000000000000000", ueList->ueList[0].eidList[1].eid.raw);
    hex32_to_bin16("00000000000202000000000000000000", ueList->ueList[0].eidList[2].eid.raw);
    hex32_to_bin16("00000000000402000000000000000000", ueList->ueList[0].eidList[3].eid.raw);
    hex32_to_bin16("00000000000602000000000000000000", ueList->ueList[0].eidList[4].eid.raw);
    hex32_to_bin16("00000000000802000000000000000000", ueList->ueList[0].eidList[5].eid.raw);
    hex32_to_bin16("00000000000a02000000000000000000", ueList->ueList[0].eidList[6].eid.raw);
    hex32_to_bin16("00000000000c02000000000000000000", ueList->ueList[0].eidList[7].eid.raw);
    hex32_to_bin16("00000000000e02000000000000000000", ueList->ueList[0].eidList[8].eid.raw);
    ueList->ueList[0].eidNum = 9;

    // die1 FE2 CTP：偶数端口 0~2（不参与 CLOS/UBG）
    hex32_to_bin16("00000000004002000000000000000000", ueList->ueList[1].eidList[0].eid.raw);
    hex32_to_bin16("00000000004202000000000000000000", ueList->ueList[1].eidList[1].eid.raw);
    ueList->ueList[1].eidNum = 2;

    // die1 FE3：portgroup EID + 偶数端口 4~10
    hex32_to_bin16("00000000007f03000000000000000000", ueList->ueList[2].eidList[0].eid.raw);
    hex32_to_bin16("00000000004403000000000000000000", ueList->ueList[2].eidList[1].eid.raw);
    hex32_to_bin16("00000000004603000000000000000000", ueList->ueList[2].eidList[2].eid.raw);
    hex32_to_bin16("00000000004803000000000000000000", ueList->ueList[2].eidList[3].eid.raw);
    hex32_to_bin16("00000000004a03000000000000000000", ueList->ueList[2].eidList[4].eid.raw);
    ueList->ueList[2].eidNum = 5;
    ueList->ueNum = 3;
}

// 断言 A6 POD 的 CLOS 层: die0 偶数端口 0-14, die1 偶数端口 4-10
static void AssertA6PodClosLayer(const nlohmann::json& layer, const char* expectedInstanceId)
{
    EXPECT_EQ(layer["net_type"].get<std::string>(), "CLOS");
    EXPECT_EQ(layer["net_instance_id"].get<std::string>(), expectedInstanceId);
    const auto& addrs = layer["rank_addr_list"];
    ASSERT_EQ(addrs.size(), 2U);
    nlohmann::json die0Ports = nlohmann::json::array();
    for (int p = 0; p <= 14; p += 2) {
        die0Ports.push_back("0/" + std::to_string(p));
    }
    nlohmann::json die1Ports = nlohmann::json::array();
    for (int p = 4; p <= 10; p += 2) {
        die1Ports.push_back("1/" + std::to_string(p));
    }
    AssertA6ClosAddr(addrs[0], "00000000003f02000000000000000000", "plane_clos_0", die0Ports);
    AssertA6ClosAddr(addrs[1], "00000000007f03000000000000000000", "plane_clos_1", die1Ports);
}

/* 产品形态读取失败：不得回落 A5 拓扑，入口直接返回错误 */
TEST_F(TopoAddrInfoTest, ut_rootinfo_product_form_invalid)
{
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_SERVER;
    char drv_path[256] = "/usr/local/Ascend2";
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_INVALID));
    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), -1);

    char buf[8192] = {0};
    bufSize = sizeof(buf);
    EXPECT_EQ(TopoAddrInfoGet(0, buf, &bufSize), -1);

    struct dcmi_spod_info spinfo;
    memset_s(&spinfo, sizeof(spinfo), 0x00, sizeof(spinfo));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));
    char path[256] = {0};
    EXPECT_EQ(TopoAddrInfoGetTopoFilePath(0, path, sizeof(path)), -1);

    UEList ueList;
    memset_s(&ueList, sizeof(ueList), 0x00, sizeof(ueList));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    size_t rootinfoLen = sizeof(buf);
    EXPECT_EQ(ServerGetRootinfo(0, mainboard_id, buf, &rootinfoLen), -1);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_a6_server_roce_ubg)
{
    /*
    模拟 A6 带 RoCE+UBG 机型（0x23）：L0/L1 为 die0(FE2)+die1(FE3) 的 CLOS 平面（硬件只上报偶数端口），
    L2 为 die1 FE14 的 UBG(UB_RTP) 出口（单 EID，端口按配置拆分为多条），L3 RoCE 无配置时跳过
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_SERVER_ROCE_UBG;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_a6_server_roce_ubg(&ueList);
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_A6));

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    ASSERT_TRUE(buf != NULL);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    // 结构化校验顶层字段
    nlohmann::json rootinfo = nlohmann::json::parse(buf);
    EXPECT_EQ(rootinfo["rank_count"].get<int>(), 1);
    EXPECT_NE(
        rootinfo["topo_file_path"].get<std::string>().find("driver/topo/960/atlas_860_1.json"), std::string::npos);
    std::map<int, const nlohmann::json*> layers = IndexLayersByNetLayer(rootinfo);
    // L0/L1/L2 必须存在; RoCE 层(level3)依赖真实XML, UT环境不保证生成
    ASSERT_GE(layers.size(), 3U);
    ASSERT_TRUE(layers.count(0) > 0);
    ASSERT_TRUE(layers.count(1) > 0);
    ASSERT_TRUE(layers.count(2) > 0);
    // L0/L1: 两个 die 的 CLOS 地址, 实例作用域分别为 Pod/SuperPod
    AssertA6ClosLayer(*layers[0], "sp_1_srv_1");
    AssertA6ClosLayer(*layers[1], "sp_1");
    // L2: UBG 出口单 EID, 配置的多个端口拆分为多条
    const nlohmann::json& level2 = *layers[2];
    EXPECT_EQ(level2["net_type"].get<std::string>(), "CLOS");
    EXPECT_EQ(level2["net_instance_id"].get<std::string>(), "cluster");
    ASSERT_EQ(level2["rank_addr_list"].size(), 1U);
    EXPECT_EQ(level2["rank_addr_list"][0]["addr"].get<std::string>(), "0000000000500e800000000000000000");
    EXPECT_EQ(level2["rank_addr_list"][0]["plane_id"].get<std::string>(), "plane_ub_rtp");
    EXPECT_EQ(level2["rank_addr_list"][0]["ports"], nlohmann::json::array({"1/16", "1/17", "1/18", "1/19"}));
    // 无 mesh 层
    for (const auto& kv : layers) {
        EXPECT_NE((*kv.second)["net_type"].get<std::string>(), "TOPO_FILE_DESC");
    }

    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_a6_server)
{
    /*
    模拟 A6 无 RoCE 无 UBG 机型（0x21）：L0/L1 为 die0(FE2)+die1(FE3) 的 CLOS 平面
    （硬件只上报偶数端口），无 UBG 层与 RoCE 层
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_SERVER;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_a6_server(&ueList);
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_A6));

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    ASSERT_TRUE(buf != NULL);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    // 结构化校验顶层字段
    nlohmann::json rootinfo = nlohmann::json::parse(buf);
    EXPECT_EQ(rootinfo["rank_count"].get<int>(), 1);
    EXPECT_NE(
        rootinfo["topo_file_path"].get<std::string>().find("driver/topo/960/atlas_860_1.json"), std::string::npos);
    std::map<int, const nlohmann::json*> layers = IndexLayersByNetLayer(rootinfo);
    // L0/L1 必须存在; 无 UBG/RoCE 层
    ASSERT_GE(layers.size(), 2U);
    ASSERT_TRUE(layers.count(0) > 0);
    ASSERT_TRUE(layers.count(1) > 0);
    // L0/L1: 按配置的 die0 FE2、die1 FE3 精确匹配
    AssertA6ClosLayer(*layers[0], "sp_1_srv_1");
    AssertA6ClosLayer(*layers[1], "sp_1");
    // 无 UBG 层
    EXPECT_TRUE(layers.count(2) == 0);
    // 无 RoCE 层
    EXPECT_TRUE(layers.count(3) == 0);
    // 无 mesh 层
    for (const auto& kv : layers) {
        EXPECT_NE((*kv.second)["net_type"].get<std::string>(), "TOPO_FILE_DESC");
    }

    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_a6_pod_ubg)
{
    /*
    模拟 A6 POD UBG 机型（0x03）：L0/L1 为 die0(FE2)+die1(FE3) 的 CLOS 平面，
    L2 为 die1 FE14 的 UBG(UB_RTP) 出口，配置端口拆分为 4 条
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_POD_UBG;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_a6_pod_ubg(&ueList);
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_A6));

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    ASSERT_TRUE(buf != NULL);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    nlohmann::json rootinfo = nlohmann::json::parse(buf);
    EXPECT_EQ(rootinfo["rank_count"].get<int>(), 1);
    EXPECT_NE(
        rootinfo["topo_file_path"].get<std::string>().find("driver/topo/960/atlas_960_1.json"), std::string::npos);
    std::map<int, const nlohmann::json*> layers = IndexLayersByNetLayer(rootinfo);
    ASSERT_GE(layers.size(), 3U);
    ASSERT_TRUE(layers.count(0) > 0);
    ASSERT_TRUE(layers.count(1) > 0);
    ASSERT_TRUE(layers.count(2) > 0);
    AssertA6PodClosLayer(*layers[0], "sp_1_srv_1");
    AssertA6PodClosLayer(*layers[1], "sp_1");
    // L2: UBG 出口单 EID, 配置的多个端口拆分为多条
    const nlohmann::json& level2 = *layers[2];
    EXPECT_EQ(level2["net_type"].get<std::string>(), "CLOS");
    EXPECT_EQ(level2["net_instance_id"].get<std::string>(), "cluster");
    ASSERT_EQ(level2["rank_addr_list"].size(), 1U);
    EXPECT_EQ(level2["rank_addr_list"][0]["addr"].get<std::string>(), "0000000000500e800000000000000000");
    EXPECT_EQ(level2["rank_addr_list"][0]["plane_id"].get<std::string>(), "plane_ub_rtp");
    EXPECT_EQ(level2["rank_addr_list"][0]["ports"], nlohmann::json::array({"1/16", "1/17", "1/18", "1/19"}));
    // 无 RoCE 层
    EXPECT_TRUE(layers.count(3) == 0);
    // 无 mesh 层
    for (const auto& kv : layers) {
        EXPECT_NE((*kv.second)["net_type"].get<std::string>(), "TOPO_FILE_DESC");
    }

    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_a6_pod_roce)
{
    /*
    模拟 A6 POD ROCE 机型（0x05）：L0/L1 为 CLOS 平面，L3 RoCE 无配置时跳过
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_POD_ROCE;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_a6_pod_roce(&ueList);
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_A6));

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    ASSERT_TRUE(buf != NULL);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    nlohmann::json rootinfo = nlohmann::json::parse(buf);
    EXPECT_EQ(rootinfo["rank_count"].get<int>(), 1);
    EXPECT_NE(
        rootinfo["topo_file_path"].get<std::string>().find("driver/topo/960/atlas_960_1.json"), std::string::npos);
    std::map<int, const nlohmann::json*> layers = IndexLayersByNetLayer(rootinfo);
    // L0/L1 必须存在; L3 RoCE 依赖真实XML, UT环境不保证生成
    ASSERT_GE(layers.size(), 2U);
    ASSERT_TRUE(layers.count(0) > 0);
    ASSERT_TRUE(layers.count(1) > 0);
    AssertA6PodClosLayer(*layers[0], "sp_1_srv_1");
    AssertA6PodClosLayer(*layers[1], "sp_1");
    // 无 UBG 层
    EXPECT_TRUE(layers.count(2) == 0);
    // 无 mesh 层
    for (const auto& kv : layers) {
        EXPECT_NE((*kv.second)["net_type"].get<std::string>(), "TOPO_FILE_DESC");
    }

    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_rootinfo_for_a6_pod_roce_1p6t_su2)
{
    /*
    模拟 A6 POD ROCE 1.6T SU2 机型（0x07）：配置与 A6 POD ROCE 完全一致
    */
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_POD_ROCE_1P6T_SU2;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_a6_pod_roce(&ueList);
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_A6));

    struct dcmi_spod_info spinfo;
    spinfo.sdid = 0x00000000;
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;
    spinfo.chassis_id = 0x00000000;
    spinfo.super_pod_type = 0x00000000;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    ASSERT_TRUE(buf != NULL);
    memset_s(buf, bufSize, 0x00, bufSize);
    int ret = TopoAddrInfoGet(0, buf, &bufSize);
    EXPECT_EQ(ret, 0);
    printf("[%s]\n", buf);

    nlohmann::json rootinfo = nlohmann::json::parse(buf);
    EXPECT_EQ(rootinfo["rank_count"].get<int>(), 1);
    EXPECT_NE(
        rootinfo["topo_file_path"].get<std::string>().find("driver/topo/960/atlas_960_1.json"), std::string::npos);
    std::map<int, const nlohmann::json*> layers = IndexLayersByNetLayer(rootinfo);
    // L0/L1 必须存在; L3 RoCE 依赖真实XML, UT环境不保证生成
    ASSERT_GE(layers.size(), 2U);
    ASSERT_TRUE(layers.count(0) > 0);
    ASSERT_TRUE(layers.count(1) > 0);
    AssertA6PodClosLayer(*layers[0], "sp_1_srv_1");
    AssertA6PodClosLayer(*layers[1], "sp_1");
    // 无 UBG 层
    EXPECT_TRUE(layers.count(2) == 0);
    // 无 mesh 层
    for (const auto& kv : layers) {
        EXPECT_NE((*kv.second)["net_type"].get<std::string>(), "TOPO_FILE_DESC");
    }

    free(buf);
}

TEST_F(TopoAddrInfoTest, ut_get_product_form_probe)
{
    /* 走真实 hal_get_product_form，覆盖加载失败、符号缺失、SocName 为空、A6 与默认形态 */
    GlobalMockObject::reset((const void*)hal_get_product_form);
    static char fakeHandle = 0;
    static bool dlopenOk = false;
    static bool dlsymOk = false;
    static const char* socName = NULL;
    static const char* (*socNameFn)() = []() -> const char* {
        return socName;
    };
    dlopenOk = false;
    dlsymOk = false;
    socName = NULL;

    void* (*fakeDlopen)(const char*, int) = [](const char* libName, int flag) -> void* {
        (void)flag;
        if (strcmp(libName, "libacl_rt.so") == 0 && dlopenOk) {
            return &fakeHandle;
        }
        return NULL;
    };
    void* (*fakeDlsym)(void*, const char*) = [](void* handle, const char* symbol) -> void* {
        if (handle == &fakeHandle && dlsymOk && strcmp(symbol, "aclrtGetSocName") == 0) {
            return (void*)socNameFn;
        }
        return NULL;
    };
    MOCKER(hal_dlopen).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(fakeDlopen));
    MOCKER(hal_dlsym).stubs().with(mockcpp::any(), mockcpp::any()).will(mockcpp::invoke(fakeDlsym));

    // 1. libacl_rt.so 加载失败：返回无效形态
    EXPECT_EQ(hal_get_product_form(), PRODUCT_FORM_INVALID);
    // 2. 库加载成功但 aclrtGetSocName 符号缺失：返回无效形态
    dlopenOk = true;
    EXPECT_EQ(hal_get_product_form(), PRODUCT_FORM_INVALID);
    // 3. 符号加载成功但 SocName 为空：返回无效形态
    dlsymOk = true;
    EXPECT_EQ(hal_get_product_form(), PRODUCT_FORM_INVALID);
    // 4. SocName 命中 A6 关键字（含小写）：返回 A6
    socName = "Ascend960PR";
    EXPECT_EQ(hal_get_product_form(), PRODUCT_FORM_A6);
    socName = "ascend960";
    EXPECT_EQ(hal_get_product_form(), PRODUCT_FORM_A6);
    // 5. 非 A6 SocName：返回默认形态
    socName = "Ascend910B";
    EXPECT_EQ(hal_get_product_form(), PRODUCT_FORM_DEFAULT);
}

/* UBG 端口添加失败：AddrAddPort 失败时 AddConfiguredPorts 返回错误，仅告警不阻断 rootinfo */
TEST_F(TopoAddrInfoTest, ut_rootinfo_for_a6_server_roce_ubg_add_port_fail)
{
    unsigned int mainboard_id = MAIN_BOARD_ID_A6_SERVER_ROCE_UBG;
    char drv_path[256] = "/usr/local/Ascend2";
    UEList ueList;
    mock_uelist_for_a6_server_roce_ubg(&ueList);
    GlobalMockObject::reset((const void*)hal_get_product_form);
    MOCKER(hal_get_product_form).stubs().will(returnValue(PRODUCT_FORM_A6));

    struct dcmi_spod_info spinfo;
    memset_s(&spinfo, sizeof(spinfo), 0x00, sizeof(spinfo));
    spinfo.super_pod_size = 128;
    spinfo.super_pod_id = 1;
    spinfo.server_index = 1;

    MOCKER(hal_get_mainboard_id).stubs().with(mockcpp::any(), outBoundP(&mainboard_id)).will(returnValue(0));
    MOCKER(hal_get_driver_install_path)
        .stubs()
        .with(outBoundP(drv_path, strlen(drv_path)), mockcpp::any())
        .will(returnValue(0));
    MOCKER(HalGetUBEntityList).stubs().with(mockcpp::any(), outBoundP(&ueList)).will(returnValue(0));
    MOCKER(hal_get_spod_info).stubs().with(mockcpp::any(), outBoundP(&spinfo)).will(returnValue(0));
    MOCKER(AddrAddPort).stubs().with(mockcpp::any(), mockcpp::any()).will(returnValue(-1));

    size_t bufSize = 0;
    EXPECT_EQ(TopoAddrInfoGetSize(0, &bufSize), 0);
    char* buf = (char*)malloc(bufSize);
    ASSERT_TRUE(buf != NULL);
    memset_s(buf, bufSize, 0x00, bufSize);
    EXPECT_EQ(TopoAddrInfoGet(0, buf, &bufSize), 0);
    EXPECT_TRUE(UtLogContains("AddConfiguredPorts: add port"));
    free(buf);
}
