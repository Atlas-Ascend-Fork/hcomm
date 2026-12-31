/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cmd_base_utils.h"
#include <algorithm>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <climits>
#include <CLI11.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mqueue.h>
#include <nlohmann_json/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <signal.h>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "topo_ascend_cluster_parser.h"
#include "cmd_base.h"
#include "store_dump_shm_data.h"
#include "store_sim_comm_pool_policy.h"
#include "store_sim_run_mode.h"
#include "sim_data_dump.h"
#include "sim_log.h"
#include "store_sim_memory_manager.h"
#include "store_sim_device_memory_manager.h"
#include "store/store_sim_resource_root.h"
#include "store_sim_comm_memory_manager.h"
#include "runtime_state/db_sim_runner_common.h"
#include "operation_data/operation_data_ops.h"
#include "sim_common_api.h"
#include "storage/table_access.h"
#include "runtime_state/db_sim_runner_ops.h"
#include "yaml-cpp/yaml.h"

using namespace HcclSim;
namespace fs = std::filesystem;

static std::atomic<bool> g_serverListenFlag{false};
static std::atomic<bool> g_runnerListenFlag{false};
static std::thread* g_serverThread = nullptr;
static std::thread* g_runnerThread = nullptr;
// 进程监控临时方案：轮次槽位文件轮询线程（RoundSlotsListen）
static std::atomic<bool> g_roundSlotStop{false};
static std::atomic<uint32_t> g_roundSlotSlots{0}; // 本轮应到进程数（0 = 尚未 mock-comm）
// pid 兜底基线：arm 时快照 Runner 最大 id，只数本轮 pid；UINT64_MAX = 快照失败，禁用兜底。
static std::atomic<uint64_t> g_roundSlotRunnerIdBase{UINT64_MAX};
static std::thread* g_roundSlotThread = nullptr;
static std::atomic<pid_t> g_hvmBashPid{0}; // 子 bash 的 pid（交互式 bash 自建进程组，pgid == pid）

static std::string MakeDataBackupTimestamp();
static void BackupAivTaskFiles(const fs::path& backupDir);

const std::string HVM_BASH_ENV_KEY = "_HVM_BASH_ENV_PATH";
const std::string g_binDir = GetBinLocation();
static void StopListenThreads();
static void ArchiveLogsAndData();

// 定义队列名称和大小配置
const char* MQ_REQ_NAME = "host_mq_request";
const char* MQ_RESP_NAME = "host_mq_response";
const int MAX_MSG_SIZE = 4096; // 单条命令最大长度
const int MAX_MSG_COUNT = 5;   // 队列深度

static const int HOST_CLIENT_RESP_TIMEOUT_MS = 5000;
// 长耗时命令 (plugin run @estimate) 的回执等待上限 (缺省 30 分钟, 可用环境变量
// HVM_CLIENT_RESP_TIMEOUT_MS 覆盖): host 在命令执行完毕后才回执 (ServerListen 内
// ParseCommand 返回后才 Send), 而 CCU MS 模式微码展开后任务量可达 10^5 级、仿真
// 耗时数十秒乃至分钟级; 若沿用普通命令的 5s 上限, 客户端会提前超时退出、提示符
// 先行返回, 造成"仿真已结束"的误解
static const int HOST_CLIENT_LONG_RESP_TIMEOUT_MS = 30 * 60 * 1000;
// 分片等待时长: host 单次回执等待切片, 切片超时后按累计耗时决定提示/退出
static const int HOST_CLIENT_WAIT_SLICE_MS = 5000;
// 等待提示输出间隔 (首次提示与普通命令上限对齐, 之后每 30s 一次)
static const int HOST_CLIENT_HINT_INTERVAL_MS = 30000;
// 客户端打开队列: ENOENT 重试上限 (覆盖 host 建队列前的启动竞态) 与轮询间隔
static const int HOST_CLIENT_OPEN_TIMEOUT_MS = 5000;
static const int HOST_CLIENT_OPEN_RETRY_INTERVAL_MS = 100;

bool g_hcclVmBashFlag{false};
#ifdef HCCLVM_LEVEL1_ONLY
// level1 裁剪构建: 唯一支持的模拟等级为 1
std::uint32_t g_hcclVmLevel{1};
#else
std::uint32_t g_hcclVmLevel{2};
#endif
std::string g_configClusterDir{""};
std::uint8_t g_hcclVmRunMode{sim::RUN_MODE_NORMAL};

static bool CheckKPoolSizeWithinShmLimit(uint64_t poolSize)
{
    struct statvfs vfs {};
    if (::statvfs("/dev/shm", &vfs) != 0) {
        HCCL_VM_WARN("statvfs(/dev/shm) failed, errno={}, skip shm limit check", errno);
        return true;
    }
    const uint64_t blockSize = vfs.f_frsize != 0 ? vfs.f_frsize : vfs.f_bsize;
    const uint64_t total = static_cast<uint64_t>(vfs.f_blocks) * blockSize;
    HCCL_VM_INFO(
        "[HCCL_VM_POOL] check kpoolsize={} bytes, /dev/shm totalsize={} bytes, withinLimit={}", poolSize, total,
        (poolSize <= total));
    if (poolSize > total) {
        HCCL_VM_ERROR("kpoolsize {} exceeds /dev/shm totalsize {} bytes", poolSize, total);
        return false;
    }
    return true;
}

bool CheckSimLevelSupported()
{
#ifdef HCCLVM_LEVEL1_ONLY
    if (g_hcclVmLevel != 1U) {
        HCCL_VM_ERROR(
            "This hccl-vm build is level1-only (northbound): simulation level {} is not supported, "
            "please use --level 1.",
            g_hcclVmLevel);
        return false;
    }
#endif
    return true;
}

static std::string ToPosixMqName(const char* name)
{
    if (name == nullptr || name[0] == '\0') {
        throw std::invalid_argument("message queue name is empty");
    }
    std::string base;
    if (name[0] == '/') {
        base = name;
    } else {
        base = "/" + std::string(name);
    }
    // POSIX 消息队列名不能包含中间斜杠（无目录层级）, 无法落到 /dev/shm/hvm_<pid>/ 下;
    // 故把根目录名后缀（hvm_<pid>）嵌进名字，实现按 hccl-vm 进程粒度隔离。
    return base + "_" + sim::SimResourceRoot::GetTag();
}

static std::string MakeMqErrorMessage(const std::string& operation, const std::string& name, int err)
{
    return operation + " message queue " + name + " failed: " + std::strerror(err);
}

static void RemoveMessageQueue(const char* name)
{
    const std::string mqName = ToPosixMqName(name);
    if (mq_unlink(mqName.c_str()) == -1 && errno != ENOENT) {
        HCCL_VM_WARN("{}", MakeMqErrorMessage("remove", mqName, errno));
    }
}

static mq_attr MakeMessageQueueAttr()
{
    mq_attr attr{};
    attr.mq_maxmsg = MAX_MSG_COUNT;
    attr.mq_msgsize = MAX_MSG_SIZE;
    return attr;
}

static timespec MakeDeadlineAfterMs(int timeoutMs)
{
    timespec deadline{};
    if (clock_gettime(CLOCK_REALTIME, &deadline) == -1) {
        throw std::runtime_error(MakeMqErrorMessage("get deadline for", "host response", errno));
    }

    deadline.tv_sec += timeoutMs / 1000;
    deadline.tv_nsec += static_cast<long>(timeoutMs % 1000) * 1000L * 1000L;
    if (deadline.tv_nsec >= 1000L * 1000L * 1000L) {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000L * 1000L * 1000L;
    }
    return deadline;
}

class PosixMessageQueue {
public:
    PosixMessageQueue(const char* name, int flags, const mq_attr* attr = nullptr) : name_(ToPosixMqName(name))
    {
        if ((flags & O_CREAT) != 0) {
            mq_ = mq_open(name_.c_str(), flags, S_IRUSR | S_IWUSR, const_cast<mq_attr*>(attr));
        } else {
            mq_ = mq_open(name_.c_str(), flags);
        }
        if (mq_ == static_cast<mqd_t>(-1)) {
            throw std::runtime_error(MakeMqErrorMessage("open", name_, errno));
        }
    }

    ~PosixMessageQueue()
    {
        if (mq_ != static_cast<mqd_t>(-1)) {
            mq_close(mq_);
        }
    }

    PosixMessageQueue(const PosixMessageQueue&) = delete;
    PosixMessageQueue& operator=(const PosixMessageQueue&) = delete;

    // 客户端打开: 仅对 ENOENT 有界重试 (覆盖 host 建队列前的启动竞态), 其余错误/超时清晰报错退出。
    static PosixMessageQueue OpenClient(const char* name, int flags)
    {
        const std::string mqName = ToPosixMqName(name);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(HOST_CLIENT_OPEN_TIMEOUT_MS);
        for (;;) {
            mqd_t fd = ::mq_open(mqName.c_str(), flags);
            if (fd != static_cast<mqd_t>(-1)) {
                return PosixMessageQueue(fd, mqName);
            }
            const int err = errno;
            if (err != ENOENT || std::chrono::steady_clock::now() >= deadline) {
                fprintf(
                    stderr,
                    "[HVM] [ERROR] 打开 host 消息队列 %s 失败: %s。host 可能未就绪或已退出, "
                    "请检查 hccl-vm start 是否存活\n",
                    mqName.c_str(), std::strerror(err));
                std::exit(EXIT_FAILURE);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(HOST_CLIENT_OPEN_RETRY_INTERVAL_MS));
        }
    }

    void Send(const void* data, size_t size, unsigned int priority) const
    {
        while (mq_send(mq_, static_cast<const char*>(data), size, priority) == -1) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(MakeMqErrorMessage("send to", name_, errno));
        }
    }

    ssize_t Receive(void* buffer, size_t size, unsigned int* priority) const
    {
        while (true) {
            ssize_t recvdSize = mq_receive(mq_, static_cast<char*>(buffer), size, priority);
            if (recvdSize >= 0) {
                return recvdSize;
            }
            if (errno != EINTR) {
                throw std::runtime_error(MakeMqErrorMessage("receive from", name_, errno));
            }
        }
    }

    bool
    TimedReceive(void* buffer, size_t size, unsigned int* priority, const timespec& deadline, ssize_t& recvdSize) const
    {
        while (true) {
            recvdSize = mq_timedreceive(mq_, static_cast<char*>(buffer), size, priority, &deadline);
            if (recvdSize >= 0) {
                return true;
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno == ETIMEDOUT) {
                return false;
            }
            throw std::runtime_error(MakeMqErrorMessage("receive from", name_, errno));
        }
    }

    // 非阻塞排空: 清掉队列内残留消息 (此前超时/被中断命令的迟到回执)。
    // 零超时的 mq_timedreceive 对空队列立即失败, 循环自然终止。
    void TryDrain() const
    {
        char buf[MAX_MSG_SIZE];
        unsigned int priority = 0;
        timespec zeroTimeout{};
        zeroTimeout.tv_sec = 0;
        zeroTimeout.tv_nsec = 0;
        while (mq_timedreceive(mq_, buf, sizeof(buf), &priority, &zeroTimeout) >= 0) {
        }
    }

private:
    PosixMessageQueue(mqd_t fd, const std::string& name) : name_(name), mq_(fd) {}

    std::string name_;
    mqd_t mq_{static_cast<mqd_t>(-1)};
};

static bool StartsWith(const std::string& value, const std::string& prefix) { return value.rfind(prefix, 0) == 0; }

// 统一清理本实例的消息队列：
// 1) 强制 unlink 本进程 host_mq_request / host_mq_response 两条队列(ToPosixMqName 拼出 hvm_<pid> 后缀);
// 2) 尽力回收 /dev/mqueue 里「宿主进程已死」的历史残留队列，避免反复崩溃重启累积到系统上限.
//    第 2 步按名字后缀 hvm_<pid> 解析出宿主 pid，仅当 pid 确认死亡(ESRCH)才 unlink，绝不误删并发存活实例.
static void CleanupMessageQueues()
{
    const std::string reqName = ToPosixMqName(MQ_REQ_NAME);
    const std::string respName = ToPosixMqName(MQ_RESP_NAME);
    if (mq_unlink(reqName.c_str()) == -1 && errno != ENOENT) {
        HCCL_VM_WARN("{}", MakeMqErrorMessage("remove", reqName, errno));
    }
    if (mq_unlink(respName.c_str()) == -1 && errno != ENOENT) {
        HCCL_VM_WARN("{}", MakeMqErrorMessage("remove", respName, errno));
    }

    DIR* dir = opendir("/dev/mqueue");
    if (dir == nullptr) {
        // /dev/mqueue 未挂载时无法枚举残留；本进程两条队列已在上方清理
        return;
    }
    for (struct dirent* entry = readdir(dir); entry != nullptr; entry = readdir(dir)) {
        const std::string name = entry->d_name;
        if (!StartsWith(name, "host_mq_request_hvm_") && !StartsWith(name, "host_mq_response_hvm_")) {
            continue;
        }
        const std::string marker = "hvm_";
        size_t pos = name.rfind(marker);
        if (pos == std::string::npos) {
            continue;
        }
        const std::string pidStr = name.substr(pos + marker.size());
        if (pidStr.empty() || pidStr.find_first_not_of("0123456789") != std::string::npos) {
            continue;
        }
        char* endp = nullptr;
        long pidVal = std::strtol(pidStr.c_str(), &endp, 10);
        if (endp == pidStr.c_str() || *endp != '\0' || pidVal <= 0 || pidVal > INT_MAX) {
            continue;
        }
        if (static_cast<pid_t>(pidVal) == getpid()) {
            continue; // 本进程队列已在上方处理
        }
        if (kill(static_cast<pid_t>(pidVal), 0) == 0 || errno != ESRCH) {
            continue; // 仍存活或状态未知，跳过并发实例
        }
        HCCL_VM_INFO("remove stale message queue /{}", name);
        if (mq_unlink(("/" + name).c_str()) == -1 && errno != ENOENT) {
            HCCL_VM_WARN("remove stale message queue /{} failed: {}", name, std::strerror(errno));
        }
    }
    closedir(dir);
}

std::string GetBinLocation()
{
    std::error_code ec;
    fs::path exePath = fs::read_symlink("/proc/self/exe", ec);
    if (ec) {
        throw std::runtime_error("read_symlink failed: " + ec.message());
    }
    fs::path binDir = exePath.parent_path();
    if (binDir.filename() == "bin") {
        return binDir.parent_path().string();
    }
    return binDir.string();
}

std::string ArgvToString(int argc, char* argv[])
{
    std::string cmd;
    for (int i = 0; i < argc; ++i) {
        std::string s = argv[i];
        // 如果包含空格，两头加引号
        if (s.find(' ') != std::string::npos) {
            cmd += "\"" + s + "\"";
        } else {
            cmd += s;
        }
        if (i < argc - 1) {
            cmd += " ";
        }
    }
    return cmd;
}

void RemoveFromLDPreload(const std::string& targetValue)
{
    HCCL_VM_DEBUG("clean LD_PRELOAD env: {}", targetValue);
    const char* curVal = std::getenv("LD_PRELOAD");

    if (curVal == nullptr) {
        return;
    }
    std::string envStr(curVal);

    // 如果当前值就是目标值，直接 unset
    if (envStr == targetValue) {
        unsetenv("LD_PRELOAD");
        return;
    }

    std::stringstream ss(envStr);
    std::string item;
    std::string envStrNew;
    bool first = true;

    while (std::getline(ss, item, ':')) {
        // 过滤空项（双冒号情况）和目标项
        if (item.empty() || item == targetValue) {
            continue;
        }
        if (!first) {
            envStrNew += ":";
        }
        envStrNew += item;
        first = false;
    }
    if (envStrNew.empty()) {
        // 如果结果为空，说明只包含要删除的项，直接 unset
        unsetenv("LD_PRELOAD");
    } else {
        // 覆盖原变量 (overwrite = 1)
        setenv("LD_PRELOAD", envStrNew.c_str(), 1);
    }
}

// 共置仿真(如 hostdpu): 所有仿真 server 的 HOST 层 RoCE 口下发为同一个真实本机 IPv4,
// 每个 rank 建域探测阶段需抢占一个 host 数据面监听端口(hostport_preempt)。hcomm 默认
// 端口段 [60000,60015] 仅 16 个, 大规格通信域(如 32-server 64-rank)必然耗尽, 导致
// HostListenPortDetect 失败、root 等不齐连接而超时。此处注入 auto(hcomm 原生支持,
// 由 OS 动态分配端口, 真实端口随 rootInfo/rankTable 上报, 不影响后续 QP 信息交换)。
// 对所有集群统一注入(非共置场景 auto 亦无副作用), 不覆盖用户显式配置。
// 只判定并打屏, 不修改本进程 environ: start 路径据此把值写进子 bash 的独立环境块,
// run(one_shot) 路径据此决定是否临时 setenv 供 system() 继承。
// 返回是否需要注入(用户已显式配置时为 false)。非 static 以便 UT 与 subcmd 复用。
bool ShouldInjectHostSocketPortRange(const std::string& clusterName)
{
    if (std::getenv("HCCL_HOST_SOCKET_PORT_RANGE") != nullptr) {
        HCCL_VM_INFO("HCCL_HOST_SOCKET_PORT_RANGE already set by user, keep it.");
        return false;
    }
    HCCL_VM_INFO(
        "cluster [{}]: set HCCL_HOST_SOCKET_PORT_RANGE=auto to avoid host data-plane port exhaustion.", clusterName);
    return true;
}

// 共置仿真: device 腿(rank table 未配 device_port)时 hcomm 的端口选取链
// (SocketManager::ServerInitAll 抢占 / GetDeviceListenPort 与 MyRank 的 fallback)
// 在 HCCL_NPU_SOCKET_PORT_RANGE 未设置时全员回退硬编码 16666; 该值随 rootInfo 广播后
// 若流入 PEER_ONLINE 真实 TCP 监听(host/device 共置同 IP 场景), 同机各进程 bind 16666
// 互撞, 仅首个 rank 存活, 其余 EI0020 EADDRINUSE。注入 auto(hcomm 原生支持, 每进程
// listen(0) 由 OS 发临时端口并回写真实值)使端口池生效, 撞车消除; OFFLINE/ONLINE 桩分支
// 不做真实 bind, 不受影响。不覆盖用户显式配置。
// 只判定并打屏, 不修改本进程 environ: start 路径据此把值写进子 bash 的独立环境块。
// 返回是否需要注入(用户已显式配置时为 false)。与 ShouldInjectHostSocketPortRange 对称;
// 非 static 以便 UT 直测判定语义。
bool ShouldInjectNpuSocketPortRange(const std::string& clusterName)
{
    if (std::getenv("HCCL_NPU_SOCKET_PORT_RANGE") != nullptr) {
        HCCL_VM_INFO("HCCL_NPU_SOCKET_PORT_RANGE already set by user, keep it.");
        return false;
    }
    HCCL_VM_INFO(
        "cluster [{}]: set HCCL_NPU_SOCKET_PORT_RANGE=auto to avoid device-plane default port 16666 collision.",
        clusterName);
    return true;
}

std::string FileInModelDir(const std::string& fileName)
{
    if (fileName == "ranktable") {
        std::string clusterInfo = InstallPath::ResolveToInstallRoot(fileName + ".json");
        std::ifstream f(clusterInfo.c_str());
        if (!f.good()) {
            return "config ranktable, but rank table file not found: " + clusterInfo;
        }
        return "";
    }
    std::string filePath = InstallPath::ResolveToInstallRoot("config/topo_meta/" + fileName + ".yaml");
    auto fileExistd = [&]() -> bool {
        std::ifstream f(filePath.c_str());
        return f.good();
    };
    if (fileExistd()) {
        return "";
    } else {
        return "[HVM] model File not found: " + filePath;
    }
}

std::string CheckClusterConfigFile(const std::string& topoFileName)
{
    if (topoFileName.empty()) {
        return "[HVM] topoFileName is empty";
    }
    // 检查topoFileName是否带.yaml后缀, 有则删除
    auto topoName = topoFileName;
    if (topoName.find(".yaml") != std::string::npos) {
        topoName.erase(topoName.find(".yaml"), 5);
    }

    std::string generateShellPath = InstallPath::ResolveToInstallRoot("script/generate_cluster_topo.sh");
    if (!fs::exists(generateShellPath)) {
        HCCL_VM_ERROR("generate_cluster_topo.sh not found: {}", generateShellPath);
        return "[HVM] generate_cluster_topo.sh not found: " + generateShellPath;
    }
    std::string clusterConfigFilePath = InstallPath::ResolveToInstallRoot("config/cluster/" + topoName + ".yaml");
    if (!fs::exists(clusterConfigFilePath)) {
        HCCL_VM_ERROR("cluster config file not found: {}", clusterConfigFilePath);
        return "[HVM] cluster config file not found: " + clusterConfigFilePath;
    }
    return "";
}

std::string GenerateClusterTopo(const std::string& topoFileName)
{
    std::string generateShellPath = InstallPath::ResolveToInstallRoot("script/generate_cluster_topo.sh");
    std::string clusterConfigFilePath = InstallPath::ResolveToInstallRoot("config/cluster/" + topoFileName + ".yaml");
    // 执行generate_cluster_topo.sh脚本（默认路径），生成集群组网
    std::string cmd = "bash " + generateShellPath + " " + clusterConfigFilePath;
    if (std::system(cmd.c_str()) != 0) {
        HCCL_VM_ERROR("generate_cluster_topo.sh failed: {}", cmd);
        return "[HVM] generate_cluster_topo.sh failed: " + cmd;
    }
    return "";
}

void ShowModel()
{
    std::string modelPath = InstallPath::ResolveToInstallRoot("cluster_model");
    if (!fs::exists(modelPath)) {
        HCCL_VM_ERROR("path not exist -> {}", modelPath);
        return;
    }
    if (!fs::is_directory(modelPath)) {
        HCCL_VM_ERROR("path not a dict -> {}", modelPath);
        return;
    }
    bool hasFiles = false;
    HCCL_VM_INFO("model : ");
    for (const auto& entry : fs::directory_iterator(modelPath)) {
        // 过滤：只关心"常规文件"，忽略子文件夹
        if (entry.is_regular_file()) {
            hasFiles = true;
            fs::path filePath = entry.path();
            HCCL_VM_INFO("  {}  [description] : ", filePath.stem().string());
            YAML::Node root = YAML::LoadFile(filePath);
            uint32_t podNum = root["meta"]["podNum"].as<uint32_t>();
            uint32_t serNum = root["meta"]["serNum"].as<uint32_t>();
            uint32_t rankNum = root["meta"]["rankNum"].as<uint32_t>();
            // boardNum: 可选(POD形态4层拓扑时声明board总数); 未配置表示server形态(每server一个隐式board0)
            if (root["meta"]["boardNum"]) {
                uint32_t boardNum = root["meta"]["boardNum"].as<uint32_t>();
                HCCL_VM_INFO("podNum: {}, serNum: {}, boardNum: {}, rankNum: {}", podNum, serNum, boardNum, rankNum);
            } else {
                HCCL_VM_INFO("podNum: {}, serNum: {}, rankNum: {}", podNum, serNum, rankNum);
            }
        }
    }
    if (!hasFiles) {
        HCCL_VM_WARN("there is no model");
    }
    return;
}

HcclVmResult InitHvmEnv(const std::string& configClusterDir, uint32_t level, bool checkOnlyMode)
{
    HCCL_VM_INFO("enter: {}", configClusterDir);
    // 启动仿真环境
    // 创建用于Host-Device通信的共享内存
    // 仅校验模式才创建大块复用区 HcclCommPool，须在其它共享内存创建前，仅一次。
    if (checkOnlyMode) {
        HCCL_VM_INFO("[HCCL_VM_POOL] check-only, poolSize={} bytes", sim::CommPoolPolicy::kPoolSize);
        // 检查大小
        if (!CheckKPoolSizeWithinShmLimit(sim::CommPoolPolicy::kPoolSize)) {
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }

        void* commPool = sim::MemoryManager::GetInstance().AllocMemByName(
            sim::CommPoolPolicy::kPoolName, sim::CommPoolPolicy::kPoolSize);
        if (commPool == nullptr) {
            HCCL_VM_ERROR("create HcclCommPool fail");
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }
    }

    if (!sim::CommunicationMemoryManager::GetInstance().InitPool()) {
        HCCL_VM_ERROR("InitPool failed");
        return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
    }

    // 解析集群拓扑，并初始化静态数据模型数据
    HCCL_VM_INFO("Initializing: Cluster Topo");
    auto topoRet = AscendClusterTopoParser::GetInstance().InitClusterTopo(configClusterDir);
    if (topoRet != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("Failed to initialize cluster topology from directory: {}", configClusterDir);
        return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
    }

    std::string checkerTag = "@checker";
    auto chkInstallRet = InstallUserPlugin(checkerTag);
    if (chkInstallRet != HCCL_SIM_HOST_SUCCESS_CMD) {
        HCCL_VM_ERROR("default plugin install fail, please check your plugin path");
    }

    ShowUserPlugin();

    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

HcclVmResult InitHvmCommEnv(
    const TopoMeta& topoMeta, const std::string& configFileName, uint32_t level, const LeafOrder* leafOrder,
    const RankPlan* rankPlan)
{
    // 通信域已初始化，则无需重复初始化
    if (AscendClusterTopoParser::GetInstance().GetClusterStatus() == HvmClusterStatus::COMM_DOMAIN_INIT_DONE) {
        HCCL_VM_ERROR("communication domain already initialized");
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    HcclVmResult ret;
    if (configFileName != "ranktable") {
        HCCL_VM_INFO("mock-comm cmd config topo yaml file, config by {}.yaml", configFileName);
        // 初始化本次算子通信域相关的表项(leafOrder: hostfile行序; rankPlan: hlt显式映射)
        ret = AscendClusterTopoParser::GetInstance().InitCommunicationDomain(topoMeta, false, leafOrder, rankPlan);
    } else {
        HCCL_VM_INFO("mock-comm cmd config rank table file, config by ranktable.json");
        std::string clusterInfo = InstallPath::ResolveToInstallRoot("data/ranktable.json");
        std::ifstream f(clusterInfo.c_str());
        if (!f.good()) {
            HCCL_VM_ERROR("ranktable.json file not found: {}", clusterInfo);
            return HcclVmResult::HCCL_SIM_E_INTERNAL;
        }
        // 从ranktable文件中读取通信域相关表项
        ret = AscendClusterTopoParser::GetInstance().ParseRanktableAndInitCommDomain(clusterInfo);
    }
    if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("failed");
        return ret;
    }
    setenv("RANK_TABLE_FILE", InstallPath::ResolveToInstallRoot("data/ranktable.json").c_str(), 1);

    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

static void StopListenThreads()
{
    g_serverListenFlag.store(false);
    g_runnerListenFlag.store(false);

    try {
        PosixMessageQueue wakeup(MQ_REQ_NAME, O_WRONLY | O_NONBLOCK);
        wakeup.Send("", 1, 0);
    } catch (...) {
    }

    if (g_serverThread && g_serverThread->joinable()) {
        g_serverThread->join();
    }
    if (g_runnerThread && g_runnerThread->joinable()) {
        g_runnerThread->join();
    }

    delete g_serverThread;
    delete g_runnerThread;

    StopRoundSlotsListen();
    if (g_roundSlotThread != nullptr && g_roundSlotThread->joinable()) {
        g_roundSlotThread->join();
    }
    delete g_roundSlotThread;
    g_serverThread = nullptr;
    g_runnerThread = nullptr;
    // g_finiListenThread = nullptr;
    g_roundSlotThread = nullptr;
}

// 进程监控方案：轮次槽位文件（<HCCL_VM_RESOURCE_ROOT>/round_slots）
// 判据：第 (deviceKey) 字节非 0 = 该 Device 上的算例进程已退出；非 0 字节数够 N 即本轮结束。
// 槽位身份用全局唯一的 deviceKey（Device 表主键），不用 setdevice 入参 deviceId；文件大小不预设，
// 进程 pwrite 时自动撑大。算例进程侧见 proxy/common/hccl_proxy_round_slot.h。
namespace {
constexpr int kRoundSlotPollMs = 1000;              // 轮询周期
constexpr int kRoundSlotProgressMs = 30000;         // 未凑齐时打进展行的周期
constexpr uint64_t kRoundSlotMaxBytes = 1ULL << 20; // 正常设备主键远小于此；超出说明配置异常

std::string RoundSlotPath() { return sim::SimResourceRoot::GetInstance().GetRoot() + "/round_slots"; }

// 日志双写：日志后端 + stdout（终端/测试框架只看屏幕），文本由同一次 fmt 拼接
void RoundSlotError(const std::string& msg)
{
    HCCL_VM_ERROR("{}", msg);
    printf("[ERROR] %s\n", msg.c_str());
    fflush(stdout);
}

// 建/清文件：O_TRUNC 复用同一 inode，已持有 fd 的算例进程仍写同一 inode
bool ResetRoundSlotFile(const std::string& path)
{
    int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        RoundSlotError(fmt::format("round slots: open {} failed, errno={}", path, errno));
        return false;
    }
    close(fd);
    return true;
}

// 子 bash 是否已在前台等输入：前台进程组就是它自己（还在跑 mpirun 时前台是 mpirun 的进程组）
bool ShellAtPrompt()
{
    const pid_t bashPid = g_hvmBashPid.load();
    return bashPid > 0 && tcgetpgrp(STDOUT_FILENO) == bashPid;
}

// 数非 0 字节；文件不存在/为空按 0（未装载不算错误），大小异常只报一次
uint32_t CountRoundSlots(const std::string& path)
{
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    if (static_cast<uint64_t>(st.st_size) > kRoundSlotMaxBytes) {
        static bool reported = false; // 只有轮询线程会走到这里，报一次即可，避免每秒刷屏
        if (!reported) {
            reported = true;
            RoundSlotError(fmt::format("round slots: abnormal file size {}, skip counting", st.st_size));
        }
        close(fd);
        return 0;
    }
    std::vector<uint8_t> slots(static_cast<size_t>(st.st_size), 0);
    ssize_t got = pread(fd, slots.data(), slots.size(), 0);
    close(fd);
    if (got <= 0) {
        return 0;
    }
    uint32_t seen = 0;
    for (ssize_t i = 0; i < got; ++i) {
        if (slots[static_cast<size_t>(i)] != 0) {
            ++seen;
        }
    }
    return seen;
}

// 快照 Runner 最大 id，隔离上一轮残留；失败置 UINT64_MAX 禁用兜底。
void SnapshotRoundRunnerIdBase()
{
    try {
        auto selected
            = sim::runtime::Db::GetByPred<sim::runtime::Runner>(HcclSim::Storage::All<sim::runtime::Runner>());
        if (!selected.ok()) {
            g_roundSlotRunnerIdBase.store(UINT64_MAX);
            return;
        }
        uint64_t base = 0;
        for (const auto& r : selected.value_or(std::vector<sim::runtime::Runner>{})) {
            if (r.id > base) {
                base = r.id;
            }
        }
        g_roundSlotRunnerIdBase.store(base);
    } catch (...) {
        g_roundSlotRunnerIdBase.store(UINT64_MAX);
    }
}

// 判死：ESRCH（不存在）或僵尸 'Z'（已退出未收尸）均算死；读取失败按活着（保守，不误判完成）。
bool RoundPidDead(pid_t pid)
{
    if (kill(pid, 0) != 0) {
        return errno == ESRCH;
    }
    char statPath[64];
    snprintf(statPath, sizeof(statPath), "/proc/%d/stat", pid);
    int fd = open(statPath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[n] = '\0';
    // comm 可能含空格/括号：取最后一个 ')' 之后的状态字符。
    char* rp = strrchr(buf, ')');
    return rp != nullptr && rp[1] == ' ' && rp[2] == 'Z';
}

// pid 兜底：数本轮（id > 快照）runner 的去重死 pid 数（覆盖崩溃/被杀漏写字节）。
uint32_t CountDeadRoundPids()
{
    const uint64_t base = g_roundSlotRunnerIdBase.load();
    if (base == UINT64_MAX) {
        return 0;
    }
    std::vector<pid_t> pids;
    try {
        auto selected
            = sim::runtime::Db::GetByPred<sim::runtime::Runner>(HcclSim::Storage::Gt(&sim::runtime::Runner::id, base));
        if (!selected.ok()) {
            return 0;
        }
        for (const auto& r : selected.value_or(std::vector<sim::runtime::Runner>{})) {
            const pid_t pid = static_cast<pid_t>(r.pid);
            if (pid > 0 && std::find(pids.begin(), pids.end(), pid) == pids.end()) {
                pids.push_back(pid);
            }
        }
    } catch (...) {
        return 0;
    }
    uint32_t dead = 0;
    for (const pid_t pid : pids) {
        if (RoundPidDead(pid)) {
            ++dead;
        }
    }
    return dead;
}
} // namespace

// mock-comm 调用：slots = 本轮要拉起的 rank 数（yaml 第三层 device 数之和）
void RoundSlotArm(uint32_t slots)
{
    // estimate 模式只拉起一个仿真进程，与 yaml 里的 device 数无关，恒按 1 计
    const bool estimateMode = sim::IsEstimateMode();
    if (estimateMode) {
        slots = 1;
    }
    if (slots == 0) {
        RoundSlotError("round slots: total rank num resolved to 0, not armed");
        g_roundSlotSlots.store(0);
        return;
    }
    // 顺序不可换：先解除装载→快照基线→清文件→最后放行 slots，防轮询拿上一轮旧基线误判完成。
    g_roundSlotSlots.store(0);
    SnapshotRoundRunnerIdBase();
    const std::string path = RoundSlotPath();
    if (!ResetRoundSlotFile(path)) {
        return;
    }
    g_roundSlotSlots.store(slots);
    HCCL_VM_INFO("round slots armed: slots={} estimate={} path={}", slots, estimateMode, path);
}

void RoundSlotsListen()
{
    auto lastProgress = std::chrono::steady_clock::now();
    while (!g_roundSlotStop.load()) {
        const uint32_t slots = g_roundSlotSlots.load();
        if (slots == 0) {
            // 本轮还没 mock-comm：不数、不打任何屏
            std::this_thread::sleep_for(std::chrono::milliseconds(kRoundSlotPollMs));
            continue;
        }
        const std::string path = RoundSlotPath();
        // 两路取或：字节（正常退出 on_exit 自报）+ 死 pid（被杀/崩溃漏写字节的兜底）。
        uint32_t seen = CountRoundSlots(path);
        if (seen < slots) {
            seen = std::max(seen, CountDeadRoundPids());
        }
        if (seen >= slots) {
            // 先解除装载再打完成信号，防覆盖下一轮 arm 的 slots。
            g_roundSlotSlots.store(0);
            // 先清空再打标志：看到标志即文件已复位（清空失败由 ResetRoundSlotFile 报 ERROR）
            (void)ResetRoundSlotFile(path);
            // 本标志由轮询线程异步打，可能正落在子 bash 刚打出的 "(hvm)$> " 之后：先用 \r 回到
            // 行首覆盖它。之后只在 bash 已在前台等输入时补一次提示符 —— 否则 bash 自己会打，
            // 两边都打就会出现两遍 "(hvm)$>"。100ms 让"已交还前台但提示符还没打出来"的窗口先落定，
            // 再用 \r 覆盖，保证任何时序下都只剩一个提示符。
            printf("\r[HCCL_VM_ROUND_PROCESSES_EXITED] workload=%u\n", slots);
            fflush(stdout);
            if (ShellAtPrompt()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                printf("\r%s", sim::GetRunModePrompt().c_str());
                fflush(stdout);
            }
            lastProgress = std::chrono::steady_clock::now();
        } else if (seen > 0) {
            // 未凑齐：有进展才打一行进展，不发标志，由测试框架超时兜底
            auto now = std::chrono::steady_clock::now();
            long long elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastProgress).count();
            if (elapsedMs >= kRoundSlotProgressMs) {
                printf("[HCCL_VM_ROUND_PROGRESS] seen=%u/%u\n", seen, slots);
                fflush(stdout);
                lastProgress = now;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kRoundSlotPollMs));
    }
}

void StopRoundSlotsListen() { g_roundSlotStop.store(true); }

static void ArchiveLogsAndData()
{
    const std::string& installRoot = InstallPath::GetHcclVmInstallAbsPath();
    if (installRoot.empty()) {
        return;
    }
    std::string archiveScript = installRoot + "/script/archive.sh";
    if (access(archiveScript.c_str(), F_OK) != 0) {
        return;
    }
    int status = system(("bash " + archiveScript).c_str());
    if (status != 0) {
        HCCL_VM_WARN("archive.sh exited with code {:d}", status);
    }
}

HcclVmResult HcclVmExit()
{
    // hccl-vm 退出清除所有使用资源
    HcclPluginManager& pluginManager = HcclPluginManager::GetInstance();
    auto ret = pluginManager.StopAllPlugins();
    StopListenThreads();
    HCCL_VM_INFO("start Destroy SharedMemory.");

    CleanupMessageQueues();

    const fs::path backupDir = fs::path(InstallPath::ResolveToInstallRoot("data/" + MakeDataBackupTimestamp()));
    BackupAivTaskFiles(backupDir);

    HCCL_VM_INFO("start Destroy ALL Resources.");
    if (sim::IsCheckOnlyMode()) {
        sim::MemoryManager::GetInstance().FreeMemByName(sim::CommPoolPolicy::kPoolName);
    }
    // 清空本进程 pid 目录（正常退出路径），不含其他实例目录。
    sim::SimResourceRoot::GetInstance().Cleanup();
    FlushLog();
    ArchiveLogsAndData();
    return ret;
}

// HcclCommPool 复用区只服务于 check-only 模式，其生命周期须随模式切换建/拆。
// 启动路径(InitHvmEnv)与退出路径(HcclVmExit)各有一次建/拆，但运行期切模式此前无人负责：
// 切进 check-only 不建池 → 大块引流目标缺失；切出 check-only 不拆池 → 4GB /dev/shm 常驻泄漏。
HcclVmResult DestroyCommPoolShm()
{
    // FreeMemByName 走 ShmClose，其 unlink 是引用计数式的：仅当本进程是最后一个持有者时才摘除文件。
    sim::MemoryManager::GetInstance().FreeMemByName(sim::CommPoolPolicy::kPoolName);

    const std::string poolPath = sim::SimResourceRoot::BuildName(sim::CommPoolPolicy::kPoolName);
    std::error_code ec;
    if (!fs::exists(poolPath, ec)) {
        HCCL_VM_INFO("HcclCommPool destroyed");
        return HcclVmResult::HCCL_SIM_SUCCESS;
    }

    // 文件仍在说明还有 rank/runner 进程持有映射（ShmClose 因此没删）。模式已切走，
    // 此处显式摘除目录项：既避免 4GB /dev/shm 常驻，也避免残留文件撞上 ShmCreate 的
    // O_EXCL 导致下次建池必然失败。已持有映射的进程不受影响（POSIX 语义）。
    HCCL_VM_WARN("HcclCommPool still mapped by other processes, unlink {} explicitly", poolPath);
    if (!fs::remove(poolPath, ec) || ec) {
        HCCL_VM_ERROR("unlink HcclCommPool failed, path: {}, err: {}", poolPath, ec.message());
        return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
    }
    HCCL_VM_INFO("HcclCommPool destroyed");
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult CreateCommPoolShm(uint64_t poolSize)
{
    HCCL_VM_INFO("[HCCL_VM_POOL] begin, size={} bytes", poolSize);
    // 建池前检查大小
    if (!CheckKPoolSizeWithinShmLimit(poolSize)) {
        return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
    }

    // 先拆一次保证干净起点：AllocMemByName 在 m_memMap 命中与 ShmCreate 失败时都返回 NULL，
    // 无法区分成因；清掉上次残留后，返回 NULL 就只可能是真失败。
    auto cleanRet = DestroyCommPoolShm();
    if (cleanRet != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("[HCCL_VM_POOL] DestroyCommPoolShm before create failed");
        return cleanRet;
    }

    void* commPool = sim::MemoryManager::GetInstance().AllocMemByName(sim::CommPoolPolicy::kPoolName, poolSize);
    if (commPool == nullptr) {
        HCCL_VM_ERROR("[HCCL_VM_POOL] create HcclCommPool failed, size={}", poolSize);
        return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
    }
    HCCL_VM_INFO("[HCCL_VM_POOL] HcclCommPool created, size={} bytes", poolSize);
    return HcclVmResult::HCCL_SIM_SUCCESS;
}

HcclVmResult InstallUserPlugin(std::string argStr)
{
    // 处理插件tag和路径
    HcclVmResult ret{HcclVmResult::HCCL_SIM_HOST_ERROR_CMD};
    if (argStr.empty() || argStr[0] != '@') {
        HCCL_VM_ERROR("plugin tag should start with '@', invalid tag: {}", argStr);
        return ret;
    }
    argStr.erase(argStr.begin());

    // 模式门禁检查：check-only 和 estimate 模式禁止安装 @runner
    if (argStr == "runner") {
        bool isCheckOnly = sim::IsCheckOnlyMode();
        bool isEstimate = sim::IsEstimateMode();

        if (isCheckOnly) {
            HCCL_VM_ERROR("Installing @runner is not allowed in check-only mode");
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }
        if (isEstimate) {
            HCCL_VM_ERROR("Installing @runner is not allowed in estimate mode");
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }
    }

    // runner 启动即回放全部未完成任务：安装前先做与 mock-comm 入口同口径的清理
    // （备份后清空动态任务表与内存映射），避免"无 runner 阶段"遗留的陈旧任务被回放——
    // 其属主进程已退出、设备 shm 已随 aclrtFree/进程退出 unlink，回放必然失败甚至拖死 runner。
    if (argStr == "runner") {
        ret = ClearDbTables();
        if (ret != HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) {
            HCCL_VM_ERROR("Failed to clear stale database tables before installing runner.");
            return ret;
        }
    }

    // 注册插件
    HcclPluginManager& pluginManager = HcclPluginManager::GetInstance();
    ret = pluginManager.RegisterPlugin(argStr);
    if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("Install plugin [{}] failed", argStr);
        return ret;
    }

    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

HcclVmResult RunUserPlugin(std::string argStr)
{
    // 插件名称提取（去掉@前缀）
    if (argStr.empty() || argStr[0] != '@') {
        HCCL_VM_ERROR("plugin tag should start with '@', invalid tag: {}", argStr);
        return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
    }
    std::string pluginName = argStr.substr(1);

    // 模式门禁检查
    bool isCheckOnly = sim::IsCheckOnlyMode();
    bool isEstimate = sim::IsEstimateMode();

    if (pluginName == "estimate") {
        // @estimate 仅在 estimate 模式可用
        if (!isEstimate) {
            HCCL_VM_ERROR(
                "Plugin @estimate is only available in estimate mode. Current mode: {}",
                isCheckOnly ? "check-only" : "normal");
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }
    } else if (pluginName == "runner" || pluginName == "checker") {
        // estimate 模式仅支持 @estimate 性能仿真插件，@runner/@checker 不支持
        if (isEstimate) {
            HCCL_VM_ERROR(
                "Plugin @{} is not supported in estimate mode: estimate mode only supports the "
                "@estimate performance-simulation plugin. Please switch to normal mode "
                "(hccl-vm mode normal) to use @{}.",
                pluginName, pluginName);
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }
        // check-only 模式禁止 @runner（与 install 门禁同一口径）
        if (pluginName == "runner" && isCheckOnly) {
            HCCL_VM_ERROR("Plugin @runner is not supported in check-only mode. Please switch to normal mode "
                          "(hccl-vm mode normal) to use @runner.");
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }
    }

    // @estimate 插件特殊处理：读取 manifest.json 并执行 entry 命令
    // (插件目录即 light_performance 包目录, tag 仍为 estimate)
    if (pluginName == "estimate") {
        std::string pluginDir = InstallPath::ResolveToInstallRoot("plugin/light_performance");
        std::string manifestPath = pluginDir + "/manifest.json";

        // 读取 manifest.json
        std::ifstream manifestFile(manifestPath);
        if (!manifestFile.is_open()) {
            HCCL_VM_ERROR("Failed to open manifest.json for @estimate: {}", manifestPath);
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }

        nlohmann::json manifest;
        try {
            manifestFile >> manifest;
        } catch (const std::exception& e) {
            HCCL_VM_ERROR("Failed to parse manifest.json: {}", e.what());
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }

        if (!manifest.contains("entry")) {
            HCCL_VM_ERROR("manifest.json missing 'entry' field");
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }

        std::string entryCmd = manifest["entry"];
        HCCL_VM_INFO("Running @estimate plugin: {}", entryCmd);

        // 终端可见的起止标记: 仿真耗时可能达分钟级 (CCU MS 模式任务量 10^5 级),
        // 客户端同步等待期间用户需要明确的执行状态
        printf(
            "[HVM] @estimate performance simulation started (results under %s/data/<timestamp>/), simulating...\n",
            pluginDir.c_str());
        fflush(stdout);

        // 切换到插件目录并执行 entry 命令
        std::string fullCmd = "cd " + pluginDir + " && " + entryCmd;
        int ret = system(fullCmd.c_str());
        if (ret != 0) {
            HCCL_VM_ERROR("@estimate plugin execution failed with code: {}", ret);
            return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
        }

        printf("[HVM] @estimate performance simulation finished\n");
        // 仿真真正结束（system 返回）才打完成标志；plugin run 返回不等于跑完，故不放 CLI 回调
        printf("[HCCL_VM_PLUGIN_RUN_FINISHED] plugin=@estimate\n");
        fflush(stdout);
        return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
    }

    // 其他插件：原有消息发送逻辑
    nlohmann::json j;
    HcclVmResult ret = DumpData(j);

    if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("DumpData failed");
        return ret;
    }
    HcclPluginManager& pluginManager = HcclPluginManager::GetInstance();
    ret = pluginManager.SendMessageToPlugin(pluginName, "status", j);
    if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("Run Plugin failed");
        return ret;
    }
    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

HcclVmResult UninstallUserPlugin(std::string argStr)
{
    std::vector<std::string> pluginTags{};

    size_t start = 0;
    size_t end = argStr.find(',');
    while (end != std::string::npos) {
        std::string tag = argStr.substr(start, end - start);
        tag.erase(tag.begin());
        pluginTags.push_back(tag);
        start = end + 1;
        end = argStr.find(',', start);
    }
    std::string lastTag = argStr.substr(start);
    lastTag.erase(lastTag.begin());
    pluginTags.push_back(lastTag);

    HcclPluginManager& pluginManager = HcclPluginManager::GetInstance();
    auto rets = pluginManager.StopPlugins(pluginTags);

    for (int i = 0; i < pluginTags.size(); ++i) {
        if (rets[i] != HcclVmResult::HCCL_SIM_SUCCESS) {
            HCCL_VM_ERROR("plugin Uninstall fail : {}", pluginTags[i]);
            return rets[i];
        }
    }

    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

void ShowUserPlugin()
{
    std::vector<std::string> listPlugins{};
    HcclPluginManager& pluginManager = HcclPluginManager::GetInstance();
    listPlugins = pluginManager.GetPluginStatus();

    if (listPlugins.empty()) {
        HCCL_VM_INFO("no plugin installed in hccl_vm");
    } else {
        for (auto& plugin : listPlugins) {
            HCCL_VM_INFO("{}", plugin);
        }
    }
    return;
}

HcclVmResult SetConsoleLogLevel(int level)
{
    (void)level;
    HCCL_VM_WARN("set console log level is disabled because ProxyConfig shared memory is removed");
    return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
}

HcclVmResult SetFileLogLevel(int level)
{
    (void)level;
    HCCL_VM_WARN("set file log level is disabled because ProxyConfig shared memory is removed");
    return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
}

HcclVmResult ShowCurrentLogLevel()
{
    HCCL_VM_WARN("show log level is disabled because ProxyConfig shared memory is removed");
    return HcclVmResult::HCCL_SIM_HOST_ERROR_CMD;
}

namespace {
// 为子 bash 构造独立环境块: 快照父进程 environ, 再覆盖子 bash 专属键,父进程 environ 全程不修改
std::vector<std::string> BuildChildBashEnv(const std::vector<std::pair<std::string, std::string>>& overrides)
{
    std::map<std::string, std::string> env;
    for (char* const* ep = environ; *ep != nullptr; ++ep) {
        const std::string entry(*ep);
        const size_t eq = entry.find('=');
        if (eq != std::string::npos) {
            env.emplace(entry.substr(0, eq), entry.substr(eq + 1));
        }
    }
    for (const auto& kv : overrides) {
        env[kv.first] = kv.second;
    }
    std::vector<std::string> block;
    block.reserve(env.size());
    for (const auto& kv : env) {
        block.push_back(kv.first + "=" + kv.second);
    }
    return block;
}
} // namespace

HcclVmResult StartHvmCmd()
{
    // 初始化HOST通信队列
    // 清理本进程两条消息队列，并回收历史崩溃残留的僵尸队列（不影响并发存活实例）
    CleanupMessageQueues();
    // 启动监听线程
    g_serverThread = new std::thread(ServerListen);
    g_runnerThread = new std::thread(RunnerListen);
    // 进程监控临时方案：轮询 <RESOURCE_ROOT>/round_slots，数够 mock-comm 声明的 N 才打标志
    g_roundSlotThread = new std::thread(RoundSlotsListen);

    // Child Process(Bash)
    // 劫持库存在性判断
    std::string hcclVmbin = InstallPath::ResolveToInstallRoot("bin/hccl-vm");
    std::string libDir = "lib/" + GetArchStr() + "/";
    std::string proxyPathL0 = InstallPath::ResolveToInstallRoot(libDir + "libhccl_proxy_level0.so");
    std::string proxyPathL1 = InstallPath::ResolveToInstallRoot(libDir + "libhccl_proxy_level1.so");
    std::string proxyPathL2 = InstallPath::ResolveToInstallRoot(libDir + "libhccl_proxy_level2.so");
    if (!fs::exists(proxyPathL0) || !fs::exists(proxyPathL2)) {
        HCCL_VM_ERROR(
            "proxy hacking .so not found: l0={}, l2={}. please check your proxy hacking .so:"
            "1. Whether the hook library has been successfully built and installed. 2. Whether the simulation level "
            "matches the proxy hook library version. Current simulation level: {}, Default simulation level: 2",
            proxyPathL0, proxyPathL2, g_hcclVmLevel);
        return HCCL_SIM_HOST_ERROR_CMD;
    }
    if (g_hcclVmLevel == 1 && !fs::exists(proxyPathL1)) {
        HCCL_VM_ERROR(
            "proxy hacking .so not found: l1={}. please check your proxy hacking .so:"
            "1. Whether the hook library has been successfully built and installed. 2. Whether the simulation level "
            "matches the proxy hook library version. Current simulation level: {}, Default simulation level: 2",
            proxyPathL1, g_hcclVmLevel);
        return HCCL_SIM_HOST_ERROR_CMD;
    }
    std::string preload = proxyPathL0 + ":" + proxyPathL2;
    if (g_hcclVmLevel == 1) {
        preload = proxyPathL0 + ":" + proxyPathL1 + ":" + proxyPathL2;
    }

    // 管道处理的用途是隔绝进程终端在std::cout中的残留
    int pipefds[2] = {-1, -1};
    if (pipe(pipefds) == -1) {
        HCCL_VM_ERROR("pipe failed");
        return HCCL_SIM_HOST_ERROR_CMD;
    }

    std::string safeBin = "'" + hcclVmbin + "'";
    std::string fdNum = std::to_string(pipefds[0]);
    std::string runModePrompt = sim::GetRunModePrompt(g_hcclVmRunMode);
    std::string bashrcHack = "__HVM_SAVED_PATH=\"$PATH\";\n"
                             "__HVM_SAVED_LD_PRELOAD=\"$LD_PRELOAD\";\n"
                             "if [ -f ~/.bashrc ]; then . ~/.bashrc; fi;\n"
                             "export PATH=\"$__HVM_SAVED_PATH:$PATH\";\n"
                             "export LD_PRELOAD=\"$__HVM_SAVED_LD_PRELOAD\";\n"
                             "__update_hvm_ps1() {\n"
                             "    case \"$1\" in\n"
                             "        check-only) PS1='(chk-only)$> ' ;;\n"
                             "        estimate) PS1='(estimate)$> ' ;;\n"
                             "        normal) PS1='(hvm)$> ' ;;\n"
                             "    esac\n"
                             "}\n"
                             "__hccl_vm_wrapper() {\n"
                             "    "
                             + safeBin
                             + " \"$@\"\n"
                               "    local rc=$?\n"
                               "    if [ \"$1\" = \"mode\" ] && [ -n \"$2\" ]; then\n"
                               "        __update_hvm_ps1 \"$2\"\n"
                               "    fi\n"
                               "    return $rc\n"
                               "}\n"
                               "alias hccl-vm='__hccl_vm_wrapper';\n"
                               "PS1='"
                             + runModePrompt
                             + "';\n"
                               "printf '%s\\n' '[HCCL_VM_START_FINISHED]';\n" // 进入子 bash 的成功打屏标志
                               "unset __HVM_SAVED_PATH __HVM_SAVED_LD_PRELOAD;\n"
                               "exec "
                             + fdNum + "<&-;\n";
    ssize_t written = write(pipefds[1], bashrcHack.c_str(), bashrcHack.size());
    if (written != static_cast<ssize_t>(bashrcHack.size())) {
        HCCL_VM_ERROR("Failed to write full script to pipe");
        close(pipefds[0]);
        close(pipefds[1]);
        return HCCL_SIM_HOST_ERROR_CMD;
    }
    close(pipefds[1]);
    g_hcclVmBashFlag = true;

    std::string devFdPath = "/dev/fd/" + std::to_string(pipefds[0]);

    char* bashArgv[]
        = {const_cast<char*>("bash"), const_cast<char*>("--rcfile"), const_cast<char*>(devFdPath.c_str()),
           const_cast<char*>("-i"), nullptr};

    // 子 bash 专属环境: 构造独立 envp 经 execve 传入
    const std::string stubDir = InstallPath::ResolveToInstallRoot("lib/" + GetArchStr() + "/stub");
    const char* curLdLib = std::getenv("LD_LIBRARY_PATH");
    // 假 libascend_hal.so 所在目录 prepend 到 LD_LIBRARY_PATH 最前: 使消费方两种加载方式
    // (编译时 DT_NEEDED 的 libhcomm 等 / 运行时 dlopen("libascend_hal.so")) 都按搜索序命中假库,
    // 替代原 dlopen 符号劫持。stub 目录须先于 CANN lib64/devlib(真实库所在)生效。
    const std::string newLdLib = (curLdLib != nullptr && curLdLib[0] != '\0') ? (stubDir + ":" + curLdLib) : stubDir;
    // g_configClusterDir 是 host 侧 ResolveToInstallRoot 后的完整集群目录，取 basename 即 cluster 名,
    // 供 LD_PRELOAD 桩在业务进程内定位 config/network/cluster/<cluster>/... 下的资源（如 hccl_rootinfo.json）。
    const std::string clusterName = std::filesystem::path(g_configClusterDir).filename().string();
    std::vector<std::pair<std::string, std::string>> childEnvOverrides = {
        {HVM_BASH_ENV_KEY, g_binDir},
        {"LD_PRELOAD", preload},
        {"HCCL_VM_INSTALL_ROOT", g_binDir},
        {"LD_LIBRARY_PATH", newLdLib},
        {"HCCL_VM_LEVEL", std::to_string(g_hcclVmLevel)},
        {"RANK_TABLE_FILE", InstallPath::ResolveToInstallRoot("data/ranktable.json")},
    };
    if (!clusterName.empty()) {
        childEnvOverrides.emplace_back("HCCL_VM_CLUSTER_NAME", clusterName);
    }
    // VM 尚未支持 AICPU 的保序下发，影响 Runner 执行，临时禁用。
    if (std::getenv("HCCL_AICPU_ORDER_LAUNCH_ENABLE") == nullptr) {
        HCCL_VM_WARN("env HCCL_AICPU_ORDER_LAUNCH_ENABLE not set, default to 0");
        childEnvOverrides.emplace_back("HCCL_AICPU_ORDER_LAUNCH_ENABLE", "0");
    }
    // 共置大规格(如 hostdpu): 未显式配置时注入 host 数据面端口 auto, 仅写入子 bash 环境块;
    // 判定与打屏在父进程完成(fork 前), 父进程 environ 不修改。
    if (ShouldInjectHostSocketPortRange(clusterName)) {
        childEnvOverrides.emplace_back("HCCL_HOST_SOCKET_PORT_RANGE", "auto");
    }
    // 同理注入 device 面端口 auto, 避免 rank 进程共置同 IP 时全员回退默认端口 16666 互撞
    if (ShouldInjectNpuSocketPortRange(clusterName)) {
        childEnvOverrides.emplace_back("HCCL_NPU_SOCKET_PORT_RANGE", "auto");
    }
    const std::vector<std::string> childEnvBlock = BuildChildBashEnv(childEnvOverrides);
    std::vector<char*> childEnvp;
    childEnvp.reserve(childEnvBlock.size() + 1);
    for (const auto& entry : childEnvBlock) {
        childEnvp.push_back(const_cast<char*>(entry.c_str()));
    }
    childEnvp.push_back(nullptr);

    // Fork Bash: 子进程只保留 execve 一个动作, 环境经 envp 传入, 父进程侧零修改。
    pid_t pid = fork();
    if (pid == -1) {
        HCCL_VM_ERROR("fork failed: {}", std::strerror(errno));
        auto ret = HcclVmExit();
        close(pipefds[0]);
        return (ret == HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD) ? HcclVmResult::HCCL_SIM_HOST_ERROR_CMD : ret;
    } else if (pid == 0) {
        execve("/bin/bash", bashArgv, childEnvp.data());
        // exec 失败必须 _exit：fork child 不运行继承进程的 atexit/静态析构
        // （可能触碰父进程 Storage 会话/SQLite 连接等继承对象）。
        _exit(1);
    } else {
        // Parent Process (Host)
        g_hvmBashPid.store(pid);
        // 等待 bash 结束 (阻塞等待，保持Host存活)
        int status;
        waitpid(pid, &status, 0);
        HCCL_VM_INFO("Shell exited. Host shutting down.");
        auto ret = HcclVmExit();
    }
    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

// 客户端回执: 携带原命令串 (超长截断), 客户端据此区分本命令的回执与历史残留回执。
// host 与 client 共用同一构造规则。
static std::string MakeClientAck(const std::string& cmd)
{
    std::string ack = "ACK:";
    const size_t limit = static_cast<size_t>(MAX_MSG_SIZE) - ack.size();
    ack += cmd.substr(0, std::min(cmd.size(), limit));
    return ack;
}

// 是否为长耗时命令: plugin run @estimate (性能仿真, CCU MS 模式下可达分钟级)
static bool IsEstimatePluginRunCmd(int argc, char* argv[])
{
    int matched = 0; // 0=未匹配, 1=已见 plugin, 2=已见 plugin run
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (matched == 0 && arg == "plugin") {
            matched = 1;
        } else if (matched == 1 && arg == "run") {
            matched = 2;
        } else if (matched == 2 && arg.rfind("@estimate", 0) == 0) {
            return true;
        } else {
            matched = 0;
        }
    }
    return false;
}

void StartHostClient(int argc, char* argv[])
{
    // host 存活快速失败: 资源根目录由 host Init 创建、死亡清理器删除, 不在则 host 已退出, 立即报错
    const char* resourceRoot = std::getenv("HCCL_VM_RESOURCE_ROOT");
    if (resourceRoot != nullptr && resourceRoot[0] != '\0' && ::access(resourceRoot, F_OK) != 0) {
        fprintf(
            stderr, "[HVM] [ERROR] host 资源根目录不存在 (%s), host 可能已退出, 请重启 hccl-vm start\n", resourceRoot);
        std::exit(EXIT_FAILURE);
    }

    // 打开队列: 对 ENOENT 有界重试, 覆盖 host 建队列前的启动竞态
    PosixMessageQueue mqReq = PosixMessageQueue::OpenClient(MQ_REQ_NAME, O_RDWR);
    PosixMessageQueue mqResp = PosixMessageQueue::OpenClient(MQ_RESP_NAME, O_RDWR);

    // 先排空回执队列: 上一个客户端超时退出后, 其命令的迟到回执会残留在队列里,
    // 若不清掉, 本次命令可能误读旧回执而提前返回 (同一命令重试时尤甚)
    mqResp.TryDrain();

    std::string cmd = ArgvToString(argc, argv);
    if (argc == 1) {
        cmd += " --help";
    }
    // 向主host发生命令行
    mqReq.Send(cmd.data(), cmd.size(), 0);

    // 等待回执: host 在 ParseCommand 返回 (即命令执行完毕) 后才回执。@estimate 仿真
    // 属长耗时命令, 采用长上限并周期性向终端提示仍在执行; 其余命令维持原有 5s 上限。
    // 客户端路径不初始化 logger, 用户可见信息直接输出到 stderr。
    const bool longRunning = IsEstimatePluginRunCmd(argc, argv);
    long totalTimeoutMs = HOST_CLIENT_RESP_TIMEOUT_MS;
    if (longRunning) {
        totalTimeoutMs = HOST_CLIENT_LONG_RESP_TIMEOUT_MS;
        const char* envMs = std::getenv("HVM_CLIENT_RESP_TIMEOUT_MS");
        if (envMs != nullptr) {
            const long parsed = std::atol(envMs);
            if (parsed > 0) {
                totalTimeoutMs = parsed;
            }
        }
    }

    const std::string expectAck = MakeClientAck(cmd);
    char buffer[MAX_MSG_SIZE];
    unsigned int priority = 0;
    const auto startTime = std::chrono::steady_clock::now();
    long nextHintMs = HOST_CLIENT_RESP_TIMEOUT_MS; // 首次提示与普通命令上限对齐
    while (true) {
        ssize_t recvdSize = 0;
        timespec deadline = MakeDeadlineAfterMs(HOST_CLIENT_WAIT_SLICE_MS);
        if (mqResp.TimedReceive(&buffer, MAX_MSG_SIZE, &priority, deadline, recvdSize)) {
            if (std::string(buffer, recvdSize) == expectAck) {
                HCCL_VM_DEBUG("Client : Command parsing response received: {}", std::string(buffer, recvdSize));
                return;
            }
            // 非本命令的回执 (其他来源的残留消息), 丢弃后继续等待
            continue;
        }
        const long elapsedMs
            = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime)
                  .count();
        if (elapsedMs >= totalTimeoutMs) {
            fprintf(
                stderr,
                "[HVM] [WARN] 等待 host 回执超时 (%ld ms), 命令可能仍在 host 端执行, "
                "请通过产物目录或 host 日志确认结果\n",
                totalTimeoutMs);
            return;
        }
        if (longRunning && elapsedMs >= nextHintMs) {
            fprintf(
                stderr, "[HVM] 命令仍在 host 端执行中 (大任务量仿真耗时较长), 已等待 %ld s, 继续等待...\n",
                elapsedMs / 1000);
            nextHintMs += HOST_CLIENT_HINT_INTERVAL_MS;
        }
    }
}

void ServerListen()
{
    // 创建队列
    g_serverListenFlag.store(true);
    mq_attr attr = MakeMessageQueueAttr();
    PosixMessageQueue mqReq(MQ_REQ_NAME, O_CREAT | O_EXCL | O_RDWR, &attr);
    PosixMessageQueue mqResp(MQ_RESP_NAME, O_CREAT | O_EXCL | O_RDWR, &attr);
    HCCL_VM_INFO("HOST Server listening...");

    while (g_serverListenFlag.load()) {
        char buffer[MAX_MSG_SIZE];
        unsigned int priority = 0;
        ssize_t recvdSize = -1;
        timespec deadline = MakeDeadlineAfterMs(500);
        if (!mqReq.TimedReceive(buffer, MAX_MSG_SIZE, &priority, deadline, recvdSize)) {
            continue;
        }

        std::string cmd(buffer, recvdSize);
        HCCL_VM_DEBUG("HOST : Command parsing request received: {}", cmd);

        // 执行接收到的命令逻辑
        ParseCommand(cmd);
        // 回执携带原命令串: 客户端据此丢弃历史残留回执 (此前超时命令的迟到回执),
        // 避免后续命令误读旧回执而提前返回
        std::string resp = MakeClientAck(cmd);
        // 发送回执, 简易回执
        mqResp.Send(resp.data(), resp.size(), 0);
    }
    HCCL_VM_INFO("HOST Server listening thread exit...");
}

bool IsRunnerAlive()
{
    int fd = open(sim::SimResourceRoot::GetRunnerLockPath().c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
        flock(fd, LOCK_UN);
        close(fd);
        return false;
    }
    close(fd);
    return true;
}

// 监听proxy进程，等待所有proxy进程进入同步状态。
// 循环监听：每轮 dump 后清空 DeviceStatus 继续监听，支持 mock-comm 后多次 run。
void RunnerListen()
{
    // dump 开关 HCCLVM_ENABLE_DUMP_DATA: 未设置或为 0 时不监听/不触发 dump，直接退出.
    const char* enableDumpData = std::getenv("HCCLVM_ENABLE_DUMP_DATA");
    if (enableDumpData == nullptr || std::string(enableDumpData).empty() || std::string(enableDumpData) == "0") {
        HCCL_VM_WARN("HCCLVM_ENABLE_DUMP_DATA is not set or 0, skip runner dump listening.");
        return;
    }
    // 空闲轮询间隔：就绪状态由 proxy 写入（aclrtSynchronizeStream）且持续到监听器
    // 消费（DeleteAll）期间不会自行消失，无需高频探测；代价是就绪发现最多延迟
    // 约一个轮询间隔，不承诺实时通知。就绪计数为 0 时等待期可能很长（建链/加载），
    // 保持 500ms。
    constexpr std::chrono::milliseconds kRunnerListenIdlePoll{500};
    // 收敛轮询间隔：就绪计数 > 0 且未达在线数的收敛窗口——设备陆续就绪的延迟
    // 敏感阶段，最后一台就绪后的发现延迟最多一个间隔；逐轮交接（每轮 DeleteAll
    // 后等 proxy 重写）时轮数多则每轮平均一半间隔的发现延迟按轮累计，缩短间隔
    // 直接压缩累计值。两次 Count 非原子的短暂不一致靠下一轮收敛，更短的间隔
    // 收敛更快，语义不变。
    constexpr std::chrono::milliseconds kRunnerListenConvergePoll{50};
    // 查询失败重试间隔：异常路径尽快恢复，与空闲轮询用途不同，保持原 10ms。
    constexpr std::chrono::milliseconds kRunnerListenErrorRetry{10};
    // 缺行(E_NOT_FOUND)重试预算：持续缺行属数据异常，超限降级避免永久自旋；执行中(E_AGAIN)不受预算约束。
    constexpr std::chrono::seconds kRunnerDumpMissingRowBudget{600};
    // 等待期日志心跳间隔：重试期间 INFO 限频，避免长算子等待刷屏。
    constexpr std::chrono::seconds kRunnerDumpAgainLogInterval{30};
    HCCL_VM_INFO("Runner listening...");
    g_runnerListenFlag.store(true);
    // againSince=本轮等待起点(心跳时长)；missingSince=缺行成因累计起点，转为执行中或非等待结果即重置。
    std::optional<std::chrono::steady_clock::time_point> againSince;
    std::optional<std::chrono::steady_clock::time_point> missingSince;
    auto lastAgainLog = std::chrono::steady_clock::time_point{};
    while (g_runnerListenFlag.load()) {
        // 1. 先计数就绪 DeviceStatus（synchronize_strategy=1，命中单列索引，数据库端
        //    计数聚合不回表）。数量为 0 时本轮无需再查 Device：原触发条件
        //    "设备数非零且数量相等"在该取值下不可能成立。
        auto readyStatusResult = sim::runtime::Db::Count<sim::runtime::DeviceStatus>(
            HcclSim::Storage::Eq(&sim::runtime::DeviceStatus::synchronize_strategy, uint64_t{1}));
        if (!readyStatusResult.ok() || !readyStatusResult.value.has_value()) {
            // 诊断串必须可见：引擎层失败不落日志（FailStatementLocked 只回填
            // DbResult），此前的固定文案把根因吞掉，一次排障 80% 时间耗在翻日志。
            HCCL_VM_WARN(
                "runner listener DeviceStatus count failed; retrying, code={}, diagnostic={}",
                static_cast<int>(readyStatusResult.code), readyStatusResult.diagnostic);
            std::this_thread::sleep_for(kRunnerListenErrorRetry);
            continue;
        }
        const auto readyStatusCount = *readyStatusResult.value;
        if (readyStatusCount == 0) {
            std::this_thread::sleep_for(kRunnerListenIdlePoll);
            continue;
        }

        // 2. 再计数在线 Device（status=1，为 (status, server_id) 索引首列，同样走
        //    数据库端计数快路）。两次计数是先后执行的独立查询，不是跨表原子快照；
        //    就绪状态持续到本轮消费，短暂不一致由下一轮轮询收敛，与原实现
        //    两次查询的语义一致。
        auto onlineDevicesResult = sim::runtime::Db::Count<sim::runtime::Device>(
            HcclSim::Storage::Eq(&sim::runtime::Device::status, uint64_t{1}));
        if (!onlineDevicesResult.ok() || !onlineDevicesResult.value.has_value()) {
            HCCL_VM_WARN(
                "runner listener Device count failed; retrying, code={}, diagnostic={}",
                static_cast<int>(onlineDevicesResult.code), onlineDevicesResult.diagnostic);
            std::this_thread::sleep_for(kRunnerListenErrorRetry);
            continue;
        }
        const auto onlineDeviceCount = *onlineDevicesResult.value;
        if (onlineDeviceCount != readyStatusCount || onlineDeviceCount == 0) {
            std::this_thread::sleep_for(kRunnerListenConvergePoll);
            continue;
        }

        if (!againSince.has_value()) {
            HCCL_VM_INFO("{:d} rank ready, dump runner data...", readyStatusCount);
        }
        const auto ret = DumpDataToFile("runner");
        if (ret == HcclVmResult::HCCL_SIM_E_AGAIN || ret == HcclVmResult::HCCL_SIM_E_NOT_FOUND) {
            // 目标算子未全员完成：保留就绪信号重试。仅持续缺行(E_NOT_FOUND)受预算降级；
            // 执行中(E_AGAIN)无限等待，长算子不被固定预算误杀（卡死由 runner stall 检测兜底）。
            const auto now = std::chrono::steady_clock::now();
            if (!againSince.has_value()) {
                againSince = now;
                lastAgainLog = now;
                HCCL_VM_INFO(
                    "{:d} rank ready but target op not finished, keep ready signals and retry...", readyStatusCount);
            }
            if (ret == HcclVmResult::HCCL_SIM_E_NOT_FOUND) {
                if (!missingSince.has_value()) {
                    missingSince = now;
                }
            } else {
                missingSince.reset();
            }
            const auto missingWaited = missingSince.has_value() ?
                                           std::chrono::duration_cast<std::chrono::seconds>(now - *missingSince) :
                                           std::chrono::seconds{0};
            if (missingSince.has_value() && missingWaited >= kRunnerDumpMissingRowBudget) {
                HCCL_VM_ERROR(
                    "target op row still missing on some rank after {:d}s, give up this round and clear ready signals",
                    missingWaited.count());
                againSince.reset();
                missingSince.reset();
            } else {
                if (now - lastAgainLog >= kRunnerDumpAgainLogInterval) {
                    lastAgainLog = now;
                    HCCL_VM_INFO(
                        "target op not finished (rowMissing={}), waited {:d}s, retrying...",
                        ret == HcclVmResult::HCCL_SIM_E_NOT_FOUND,
                        std::chrono::duration_cast<std::chrono::seconds>(now - *againSince).count());
                }
                std::this_thread::sleep_for(kRunnerListenIdlePoll);
                continue;
            }
        } else {
            againSince.reset();
            missingSince.reset();
            if (ret != HcclVmResult::HCCL_SIM_SUCCESS) {
                HCCL_VM_WARN("dump data to file failed. ret: {:d}", static_cast<int>(ret));
            }
        }

        // 清空本轮状态，下一轮由 proxy 重新写入 synchronize_strategy=1。
        (void)sim::runtime::Db::DeleteAll<sim::runtime::DeviceStatus>(HcclSim::Storage::ClearMode::KEEP_SEQUENCE);
    }
    HCCL_VM_INFO("Runner listening thread exit.");
}

int ParseCommand(std::string& cmd)
{
    CLI::App app{"Hccl Virtual Simulator"};
    app.set_help_all_flag("--help-all", "show all the sub command help");
    auto commands = CommandRegistry::CreateAll();

    for (auto& command : commands) {
        command->Setup(app);
    }
    try {
        app.parse(cmd, true);            // true 表示命令第一个字段为程序名
    } catch (const CLI::ParseError& e) { // 非help请求，强行打印help
        if (e.get_exit_code() != 0) {
            std::cerr << "[HVM] [ERROR] para error, please check:\n\n" << app.help() << std::endl;
        }
        if (g_hcclVmBashFlag) {
            app.exit(e);
        } else {
            std::exit(app.exit(e));
        }
    }
    for (const auto& command : commands) {
        if (command->ExitCode() != 0) {
            return command->ExitCode();
        }
    }
    return 0;
}

static void BackupDatabase(const std::string& srcPath)
{
    if (!fs::exists(srcPath)) {
        HCCL_VM_INFO("Source database {} does not exist, skipping backup.", srcPath);
        return;
    }

    fs::path dataDir = fs::path(InstallPath::ResolveToInstallRoot("data"));
    fs::create_directories(dataDir);

    auto now = std::chrono::system_clock::now();
    auto timeT = std::chrono::system_clock::to_time_t(now);
    std::tm tmBuf{};
    localtime_r(&timeT, &tmBuf);
    std::ostringstream oss;
    oss << std::put_time(&tmBuf, "%Y%m%d_%H%M%S");

    std::string destPath = (dataDir / ("hccl_vm_data_backup_" + oss.str() + ".db")).string();

    auto ret = sim::operation::BackupOperationData(destPath);
    if (ret != HcclSim::HCCL_SIM_SUCCESS) {
        HCCL_VM_ERROR("Failed to backup database to {}", destPath);
    } else {
        HCCL_VM_INFO("Database backed up to: {}", destPath);
    }
}

static std::string MakeDataBackupTimestamp()
{
    auto now = std::chrono::system_clock::now();
    auto timeT = std::chrono::system_clock::to_time_t(now);
    std::tm tmBuf{};
    localtime_r(&timeT, &tmBuf);
    std::ostringstream oss;
    oss << std::put_time(&tmBuf, "%Y%m%d%H%M%S");
    return oss.str();
}

static bool EnsureBackupDir(const fs::path& backupDir)
{
    std::error_code ec;
    fs::create_directories(backupDir, ec);
    if (ec) {
        HCCL_VM_WARN("failed to create backup directory {}: {}", backupDir.string(), ec.message());
        return false;
    }
    return true;
}

static void BackupBinFiles(const fs::path& backupDir)
{
    fs::path dataDir = fs::path(InstallPath::ResolveToInstallRoot("data"));
    std::vector<fs::path> binFiles
        = {dataDir / "runner_hcclvm_instr_data.bin", dataDir / "runner_hcclvm_syn_data.bin",
           dataDir / "runner_hcclvm_task_data.bin"};

    bool hasBinFile = std::any_of(binFiles.begin(), binFiles.end(), [](const fs::path& f) {
        return fs::exists(f);
    });
    if (!hasBinFile) {
        return;
    }

    if (!EnsureBackupDir(backupDir)) {
        return;
    }

    std::error_code ec;
    for (const auto& f : binFiles) {
        if (!fs::exists(f)) {
            continue;
        }
        fs::rename(f, backupDir / f.filename(), ec);
        if (ec) {
            HCCL_VM_WARN("failed to move {} to {}: {}", f.string(), (backupDir / f.filename()).string(), ec.message());
        }
    }
}

static void BackupAivTaskFiles(const fs::path& backupDir)
{
    fs::path dataDir = fs::path(InstallPath::ResolveToInstallRoot("data"));
    std::error_code ec;
    if (!fs::exists(dataDir, ec) || ec || !fs::is_directory(dataDir, ec)) {
        if (ec) {
            HCCL_VM_WARN("failed to access data directory {}: {}", dataDir.string(), ec.message());
        }
        return;
    }

    std::vector<fs::path> aivTaskFiles;
    static const std::string aivFilePrefix = "hcclvm_aiv_";
    fs::directory_iterator iter(dataDir, ec);
    if (ec) {
        HCCL_VM_WARN("failed to iterate data directory {}: {}", dataDir.string(), ec.message());
        return;
    }
    for (const fs::directory_iterator end; iter != end; iter.increment(ec)) {
        if (ec) {
            HCCL_VM_WARN("failed to iterate data directory {}: {}", dataDir.string(), ec.message());
            return;
        }

        const fs::path filePath = iter->path();
        std::error_code statusEc;
        const fs::file_status status = fs::symlink_status(filePath, statusEc);
        if (statusEc || !fs::is_regular_file(status)) {
            continue;
        }

        const std::string fileName = filePath.filename().string();
        if (StartsWith(fileName, aivFilePrefix)) {
            aivTaskFiles.emplace_back(filePath);
        }
    }

    if (aivTaskFiles.empty()) {
        return;
    }
    if (!EnsureBackupDir(backupDir)) {
        return;
    }

    for (const auto& f : aivTaskFiles) {
        ec.clear();
        fs::rename(f, backupDir / f.filename(), ec);
        if (ec) {
            HCCL_VM_WARN("failed to move {} to {}: {}", f.string(), (backupDir / f.filename()).string(), ec.message());
        }
    }
}

HcclVmResult ClearDbTables()
{
    const fs::path backupDir = fs::path(InstallPath::ResolveToInstallRoot("data/" + MakeDataBackupTimestamp()));
    BackupBinFiles(backupDir);
    BackupAivTaskFiles(backupDir);
    BackupDatabase(InstallPath::ResolveToInstallRoot("data/hccl_vm_data.db"));

    // 1. 清空静态操作数据表（迁移前 DELETE FROM 语义：保留自增序列）
    (void)sim::operation::ClearStaticData();

    // 2. 销毁全部动态任务表 (opTask_P_*)：枚举物理表并按 PID scope 逐一销毁
    (void)sim::operation::DropDynamicData();

    // 3. 清空 RunnerDB (内存/SHM) 表。单次清空表直接走一次性原子入口
    //    （CcuResource 表已随 main 分支清理移除，无逐行重写需求）。
    (void)sim::runtime::Db::DeleteAll<sim::runtime::PhyMemBlock>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::VirtualMemBlock>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    // Destroy 只使句柄失效，已入队任务仍需更新 Event。旧任务表清空后，统一清除全部 Event 并重置 ID。
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Event>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    // IPC 导入映射随内存表一起清：地址值跨 run 会复用，残留行会让新 run 命中过期属主
    (void)sim::runtime::Db::DeleteAll<sim::runtime::IpcMemImport>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::RaDevice>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::RaContext>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::RaQP>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::RaJetty>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::EndPointPair>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Link>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::Update<sim::runtime::EndPoint>(
        HcclSim::Storage::Ne(&sim::runtime::EndPoint::status, uint8_t{0}),
        HcclSim::Storage::Set(&sim::runtime::EndPoint::status, uint8_t{0}));
    (void)sim::runtime::Db::DeleteAll<sim::runtime::MemoryLayout>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::SimModelData>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::CcuChannel>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::DeviceStatus>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Task>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Stream>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Context>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Runner>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::RaSocketPair>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::TopoMetaConfig>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::RankEidMap>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::HcclThread>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::HcclChannel>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::CommunicatorDestroySync>(
        HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Communicator>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Notify>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::HcclBuffer>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::HcclMem>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::HcommEndpoint>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    (void)sim::runtime::Db::DeleteAll<sim::runtime::HcommMemReg>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    auto engineCtxResetFn = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "HcclEngineCtxResetAll"));
    if (engineCtxResetFn != nullptr) {
        engineCtxResetFn();
    }

    // 仅清理本进程 pid 目录下的遗留 DEV/ra_sock_ 文件，不整机扫 /dev/shm（跨实例隔离）。
    sim::SimResourceRoot::GetInstance().CleanShmByPrefix({"DEV", "ra_sock_"});

    return HcclVmResult::HCCL_SIM_HOST_SUCCESS_CMD;
}

extern uint64_t g_cur_server_key;

HcclVmResult HcclVmResetCommDomain()
{
    AscendClusterTopoParser::GetInstance().SetClusterStatus(HvmClusterStatus::COMM_DOMAIN_UNINIT);
    // 重置 Host 进程中缓存的 server key与通信域配置缓存，防止跨用例残留
    g_cur_server_key = 0;
    sim::runtime::ResetCommConfigData();
    // 重置device的逻辑ID
    auto ret2 = sim::runtime::ResetAllDeviceLogicId();
    if (!ret2) {
        HCCL_VM_ERROR("reset all device logic id failed.");
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }
    // 清除Communicator表
    (void)sim::runtime::Db::DeleteAll<sim::runtime::Communicator>(HcclSim::Storage::ClearMode::RESET_SEQUENCE);
    return ClearDbTables();
}

// ---------------------------------------------------------------------------
// topo.json 数据源解析辅助 (LinkTopoFile 专用)
//
// 从"硬编码 superpod0/server0"改为"按 id 升序扫描第一个存在的 topo.json":
// 集群 yaml 的 super_pod_id/server_id 由用户可配, 手工配置的集群可能不从 0
// 开始编号, 硬编码路径会失效。扫描口径与 ClusterTopoParser 建库遍历
// (ParseTrailingId/SortDirsById) 保持一致, 保证 hcomm 探测拿到的 topo.json
// 与建库解析的首个 server 是同一份文件。
// ---------------------------------------------------------------------------
namespace {

// 从目录名解析层级id: 取"前缀之后的尾部连续数字" (如 superpod0 -> 0)。
// 前缀匹配大小写不敏感(兼容 SuperPod0/Server0), 尾部必须全为数字;
// 与 topo_cluster_parser.cc 的 ParseTrailingId 同口径, 避免两处排序错位。
// 参数：dirName - 目录名(不含路径); prefix - 层级前缀(如 "superpod"/"server")
// 返回值：解析成功返回true且id带出解析结果; 否则返回false
bool ParseTopoDirId(const std::string& dirName, const std::string& prefix, int& id)
{
    if (dirName.size() <= prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(dirName[i]))
            != std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    std::string numStr = dirName.substr(prefix.size());
    for (char c : numStr) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    try {
        id = std::stoi(numStr);
    } catch (...) {
        return false;
    }
    return true;
}

// 收集目录下匹配前缀的子目录(如 superpod*/server*)并按解析出的id升序排序。
// 不能用字符串字典序("server10" < "server2" 会错位); 无法解析id的目录排在
// 最后(保持原相对顺序); 目录打不开时输出为空。
// 参数：parentDir - 父目录; prefix - 子目录名前缀; out - [out]排序后的完整路径列表
void CollectTopoDirsSorted(const std::string& parentDir, const std::string& prefix, std::vector<std::string>& out)
{
    out.clear();
    DIR* dir = opendir(parentDir.c_str());
    if (dir == nullptr) {
        return;
    }
    std::vector<std::pair<int, std::string>> items;
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name == "." || name == "..") {
            continue;
        }
        std::string fullPath = parentDir + "/" + name;
        struct stat st;
        if (stat(fullPath.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            continue;
        }
        int id = -1;
        if (!ParseTopoDirId(name, prefix, id)) {
            HCCL_VM_WARN("cannot parse id from dir name[{}](prefix[{}]), put it last", name.c_str(), prefix.c_str());
            id = INT32_MAX;
        }
        items.emplace_back(id, fullPath);
    }
    closedir(dir);
    std::stable_sort(items.begin(), items.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    out.reserve(items.size());
    for (auto& item : items) {
        out.push_back(std::move(item.second));
    }
}

// 在集群目录下按 superpod* -> server* 的id升序顺序扫描, 返回第一个存在
// topo.json 的路径; 一个都找不到时返回空串(调用方 fail-fast 报错)。
// 拓扑文件为 server/POD 级同构文件(各 server 由同一份配置生成, 逐字节相同),
// 业务侧(hcomm/level1劫持层)全局只加载一份并以 ranktable 的 local_id 匹配边,
// 故取首个即可; 排序保证取到的是与建库遍历同口径的"第一个 server"。
// 参数：clusterDir - 集群配置目录(config/network/cluster/<name>)
// 返回值：首个存在的 <superpodX>/<serverY>/topo.json 完整路径; 未找到返回空串
std::string ResolveFirstServerTopoPath(const std::string& clusterDir)
{
    std::vector<std::string> superpods;
    CollectTopoDirsSorted(clusterDir, "superpod", superpods);
    for (const auto& spDir : superpods) {
        std::vector<std::string> servers;
        CollectTopoDirsSorted(spDir, "server", servers);
        for (const auto& srvDir : servers) {
            std::string topoPath = srvDir + "/topo.json";
            std::error_code ec;
            if (fs::is_regular_file(topoPath, ec)) {
                return topoPath;
            }
        }
    }
    return "";
}

// 在data/目录下建立指向target的相对路径软链接(幂等重建+跟随校验)。
// 供 LinkTopoFile 建 topo.json 与 data/cluster 两处链接共用: 相对链接保证
// install目录整体搬迁不断链; 先remove再create保证重复调用/换--model时幂等替换。
// 参数：dataDir - data目录路径; linkName - 链接名(如 "topo.json"/"cluster");
//       target - 链接目标路径
// 返回值：成功返回链接目标显示串(相对或绝对); 建链失败或目标不可读返回空串
std::string CreateDataRelSymlink(const fs::path& dataDir, const std::string& linkName, const std::string& target)
{
    const fs::path linkPath = dataDir / linkName;
    std::error_code ec;
    fs::remove(linkPath, ec); // 幂等: 清掉旧的软链接或旧拷贝文件
    fs::path linkTarget = fs::relative(target, dataDir, ec);
    if (ec) {
        linkTarget = fs::path(target); // 取相对路径失败时回退绝对路径
        ec.clear();
    }
    fs::create_symlink(linkTarget, linkPath, ec);
    // exists跟随链接校验: 建链失败或目标不可读均视为失败
    if (ec || !fs::exists(linkPath)) {
        HCCL_VM_ERROR("create data symlink failed. link: {}, target: {}", linkPath.string(), linkTarget.string());
        return "";
    }
    return linkTarget.string();
}

} // namespace

// 在data/目录下建立集群配置的软链接, 取代旧的物理拷贝, 运行时数据统一收敛到
// data/目录管理:
//   data/topo.json        -> 首个server的topo.json (hcomm探测stub与level1的
//                            /etc/hccl_rootinfo.json校验的统一读取入口)
//   data/cluster          -> 集群配置目录 (管理视图, topo/rootinfo/servers_info
//                            整体在data/下可见, 无运行时代码从该路径读取)
// 源topo.json按 superpod*/server* 数字id升序扫描第一个存在的(取代旧硬编码
// superpod0/server0, 兼容手工配置id不从0开始的集群); 幂等重建(先remove再建链);
// 相对链接保证install目录整体搬迁不断链; 改topo.json无需同步拷贝, 换--model
// 重启即自动指向新集群拓扑。
// 参数：clusterDir - 集群配置目录(config/network/cluster/<name>)
// 返回值：HCCL_SIM_SUCCESS 建链并校验成功; HCCL_SIM_E_INTERNAL 找不到topo.json、
//         建链失败或/etc/hccl_rootinfo.json的topo_file_path校验不通过
// 副作用：创建 <install>/data/ 目录(不存在时), 删除并重建 data/topo.json 与
//         data/cluster 两个链接
HcclVmResult LinkTopoFile(const std::string& clusterDir)
{
    // 1. 解析源topo.json: 集群中首个server/POD的topo.json(两种形态均位于server目录):
    //   server形态(3层): superpodX/serverY/topo.json (server内local_id)
    //   POD形态(4层)   : superpodX/serverY/topo.json (POD级单份, local_id为POD全局id
    //                    = board_id * 每board卡数 + board内物理id)
    std::string srcPath = ResolveFirstServerTopoPath(clusterDir);
    if (srcPath.empty()) {
        HCCL_VM_ERROR("no topo.json found under cluster dir: {}", clusterDir);
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    // 2. data/topo.json: 业务侧(hcomm探测stub/level1的/etc/hccl_rootinfo.json
    // 校验)的统一读取入口
    const fs::path dataDir = fs::path(InstallPath::ResolveToInstallRoot("data"));
    std::error_code ec;
    fs::create_directories(dataDir, ec);
    const std::string destPath = (dataDir / "topo.json").string();

    // 幂等重建: 删除旧的软链接或旧拷贝文件(main.cc启动时的remove_all(data)
    // 只删链接本身不碰目标, 此处再兜底一次, 支持不重启进程直接换--model)
    const std::string topoTarget = CreateDataRelSymlink(dataDir, "topo.json", srcPath);
    if (topoTarget.empty()) {
        HCCL_VM_ERROR("create topo.json symlink failed. dest: {}", destPath);
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    // 3. data/cluster: 目录级链接, 本次运行绑定的集群配置(topo.json/
    // hccl_rootinfo.json/servers_info.json及board级rootinfo)整体在data/下可见;
    // 纯管理视图, 无运行时代码从该路径读取
    const std::string cfgLinkPath = (dataDir / "cluster").string();
    const std::string cfgTarget = CreateDataRelSymlink(dataDir, "cluster", clusterDir);
    if (cfgTarget.empty()) {
        HCCL_VM_ERROR("create cluster symlink failed. dest: {}", cfgLinkPath);
        return HcclVmResult::HCCL_SIM_E_INTERNAL;
    }

    // 4. 校验/etc/hccl_rootinfo.json文件中topo_file_path路径是否为destPath
    std::string topoFilePath = "/etc/hccl_rootinfo.json";
    std::ifstream rootinfoFile(topoFilePath, std::ios::binary);
    if (rootinfoFile.is_open()) {
        std::string line;
        while (std::getline(rootinfoFile, line)) {
            if (line.find("topo_file_path") != std::string::npos) {
                if (line.find(destPath) == std::string::npos) {
                    HCCL_VM_ERROR("wrong topo_file_path in rootinfo.json file. path: {}", topoFilePath);
                    return HcclVmResult::HCCL_SIM_E_INTERNAL;
                }
                break;
            }
        }
        rootinfoFile.close();
    } else {
        HCCL_VM_WARN("{} not exist", topoFilePath);
    }

    HCCL_VM_INFO("topo.json symlink created. {} -> {}", destPath, topoTarget);
    HCCL_VM_INFO("cluster symlink created. {} -> {}", cfgLinkPath, cfgTarget);

    return HcclVmResult::HCCL_SIM_SUCCESS;
}
