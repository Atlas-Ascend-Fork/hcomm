/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "store_sim_shm_ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/shm.h>
#include <sys/stat.h>
#include <unordered_map>
#include <unistd.h>
#include <errno.h>

#include "sim_log.h"
#include "store_sim_resource_root.h"

// fixedVa 数据区与 ShmHead 分离映射，按数据 VA 保存本进程内的控制头地址和实际映射长度。
struct FixedVaShmMapping {
    void* head;
    size_t size;
};
static std::mutex g_fixedVaShmMutex;
static std::unordered_map<void*, FixedVaShmMapping> g_fixedVaShmHeads;

static void* GetShmHead(void* shm)
{
    std::lock_guard<std::mutex> lock(g_fixedVaShmMutex);
    auto it = g_fixedVaShmHeads.find(shm);
    return it != g_fixedVaShmHeads.end() ? it->second.head : (char*)shm - SHM_HEAD_SIZE;
}

static size_t GetShmTotalSize(size_t dataSize) { return SHM_HEAD_SIZE + dataSize; }

// 大小端转换函数
static uint32_t Swap32(uint32_t value)
{
    return ((value & 0x000000FF) << 24) | ((value & 0x0000FF00) << 8) | ((value & 0x00FF0000) >> 8)
           | ((value & 0xFF000000) >> 24);
}

static uint64_t Swap64(uint64_t value)
{
    return ((value & 0x00000000000000FFULL) << 56) | ((value & 0x000000000000FF00ULL) << 40)
           | ((value & 0x0000000000FF0000ULL) << 24) | ((value & 0x00000000FF000000ULL) << 8)
           | ((value & 0x000000FF00000000ULL) >> 8) | ((value & 0x0000FF0000000000ULL) >> 24)
           | ((value & 0x00FF000000000000ULL) >> 40) | ((value & 0xFF00000000000000ULL) >> 56);
}

// 检测当前架构是否为大端
static int IsBigEndian()
{
    union {
        uint32_t i;
        char c[4];
    } bint = {0x01020304};
    return bint.c[0] == 1;
}

// 平台相关的字节序转换
static uint32_t ToLe32(uint32_t value)
{
    if (IsBigEndian()) {
        return Swap32(value);
    }
    return value;
}

static uint64_t ToLe64(uint64_t value)
{
    if (IsBigEndian()) {
        return Swap64(value);
    }
    return value;
}

static uint32_t FromLe32(uint32_t value)
{
    if (IsBigEndian()) {
        return Swap32(value);
    }
    return value;
}

static uint64_t FromLe64(uint64_t value)
{
    if (IsBigEndian()) {
        return Swap64(value);
    }
    return value;
}

void* ShmCreate(const char* name, size_t size)
{
    if (!name || size == 0) {
        HCCL_VM_ERROR("create: name is nullptr or size is 0");
        return nullptr;
    }

    std::string fullName = sim::SimResourceRoot::BuildName(name);
    int shmFd = open(fullName.c_str(), O_CREAT | O_RDWR | O_EXCL, 0666);
    if (shmFd == -1) {
        HCCL_VM_ERROR("create: open failed, name: {} errno:{}", fullName, errno);
        return nullptr;
    }

    size_t totalSize = GetShmTotalSize(size);
    if (ftruncate(shmFd, totalSize) == -1) {
        HCCL_VM_ERROR("create: ftruncate failed, name: {} errno:{}", fullName, errno);
        close(shmFd);
        unlink(fullName.c_str());
        return nullptr;
    }

    void* addr = mmap(nullptr, totalSize, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd, 0);
    int err = errno;
    close(shmFd);

    if (addr == MAP_FAILED) {
        unlink(fullName.c_str());
        HCCL_VM_ERROR("create: mmap failed, name: {} errno:{}", fullName, err);
        return nullptr;
    }

    ShmHead* head = (ShmHead*)addr;
    head->magic = ToLe32(SHM_MAGIC);
    head->version = ToLe32(SHM_VERSION);
    strncpy(head->name, fullName.c_str(), sizeof(head->name) - 1);
    head->name[sizeof(head->name) - 1] = '\0';
    head->size = ToLe64(size);
    head->lock = 0;
    head->refCount = 1;
    HCCL_VM_DEBUG(
        "create name: {}, size: {:d}, ptr: {:p} ref:{:d}", head->name, size, (char*)addr + SHM_HEAD_SIZE,
        (int)head->refCount);
    return (char*)addr + SHM_HEAD_SIZE;
}

void* ShmOpen(const char* name, size_t* size, void* fixedVa, size_t fixedVaSize)
{
    if (!name) {
        HCCL_VM_ERROR("open: name is nullptr");
        return nullptr;
    }

    std::string fullName = sim::SimResourceRoot::BuildName(name);
    int shmFd = open(fullName.c_str(), O_RDWR, 0666);
    if (shmFd == -1) {
        HCCL_VM_ERROR("open: open failed, name: {} errno:{}", fullName, errno);
        return nullptr;
    }

    struct stat statBuf;
    if (fstat(shmFd, &statBuf) == -1) {
        HCCL_VM_ERROR("open: fstat failed, name: {} errno:{}", fullName, errno);
        close(shmFd);
        return nullptr;
    }

    const bool isFixedVa = fixedVa != nullptr;
    if (isFixedVa && statBuf.st_size <= SHM_HEAD_SIZE) {
        HCCL_VM_ERROR("open: invalid file size, name: {}, size:{:d}", fullName, statBuf.st_size);
        close(shmFd);
        return nullptr;
    }

    // fixedVa 只固定用户数据区；控制头单独由内核选址，避免占用对称 VA 前一页。
    const size_t mapSize = isFixedVa ? SHM_HEAD_SIZE : static_cast<size_t>(statBuf.st_size);
    void* addr = mmap(nullptr, mapSize, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd, 0);
    int err = errno;
    if (addr == MAP_FAILED) {
        close(shmFd);
        HCCL_VM_ERROR("open: mmap failed, name: {} errno:{}", fullName, err);
        return nullptr;
    }

    ShmHead* head = (ShmHead*)addr;
    if (FromLe32(head->magic) != SHM_MAGIC) {
        HCCL_VM_ERROR("open: invalid magic number, name: {}", fullName);
        munmap(addr, mapSize);
        close(shmFd);
        return nullptr;
    }

    const uint64_t dataSize = FromLe64(head->size);
    if (isFixedVa
        && (dataSize != static_cast<uint64_t>(statBuf.st_size - SHM_HEAD_SIZE) || fixedVaSize == 0
            || fixedVaSize > dataSize)) {
        HCCL_VM_ERROR(
            "open: inconsistent data size, name: {}, file:{:d}, head:{:d}, requested:{:d}", fullName,
            static_cast<uint64_t>(statBuf.st_size - SHM_HEAD_SIZE), dataSize, fixedVaSize);
        munmap(addr, SHM_HEAD_SIZE);
        close(shmFd);
        return nullptr;
    }
    *size = isFixedVa ? fixedVaSize : static_cast<size_t>(dataSize);

    void* data = (char*)addr + SHM_HEAD_SIZE;
    if (isFixedVa) {
        data = mmap(fixedVa, *size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, shmFd, SHM_HEAD_SIZE);
        err = errno;
        if (data == MAP_FAILED) {
            HCCL_VM_ERROR("open: fixed data mmap failed, name: {}, want:{:p}, errno:{}", fullName, fixedVa, err);
            munmap(addr, SHM_HEAD_SIZE);
            close(shmFd);
            return nullptr;
        }
    }
    close(shmFd);

    // 增加引用计数
    uint32_t current_count = FromLe32(head->refCount);
    uint32_t new_count = current_count + 1;
    while (!__sync_bool_compare_and_swap(&head->refCount, ToLe32(current_count), ToLe32(new_count))) {
        current_count = FromLe32(head->refCount);
        new_count = current_count + 1;
    }
    if (isFixedVa) {
        std::lock_guard<std::mutex> lock(g_fixedVaShmMutex);
        g_fixedVaShmHeads.emplace(data, FixedVaShmMapping{head, *size});
    }
    HCCL_VM_DEBUG("open name: {}, size: {:d}, ptr: {:p}", head->name, *size, data);
    return data;
}

void ShmClose(void* shm)
{
    if (!shm) {
        HCCL_VM_ERROR("close: shm is nullptr");
        return;
    }

    ShmHead* head = (ShmHead*)GetShmHead(shm);
    size_t dataSize = FromLe64(head->size);

    char tmp[256] = {0};
    strncpy(tmp, head->name, sizeof(tmp) - 1);

    int refCount = __sync_fetch_and_sub(&head->refCount, 1);
    int ref = head->refCount;
    bool isFixedVa = false;
    {
        std::lock_guard<std::mutex> lock(g_fixedVaShmMutex);
        auto it = g_fixedVaShmHeads.find(shm);
        if (it != g_fixedVaShmHeads.end()) {
            isFixedVa = true;
            dataSize = it->second.size;
            g_fixedVaShmHeads.erase(it);
        }
    }
    if (isFixedVa) {
        munmap(shm, dataSize);
        munmap(head, SHM_HEAD_SIZE);
    } else {
        munmap(head, GetShmTotalSize(dataSize));
    }
    if (refCount == 1) {
        // 最后一个引用，删除共享内存
        HCCL_VM_DEBUG("close name: {}, ptr: {:p}", tmp, (char*)head);
        unlink(tmp);
    } else {
        HCCL_VM_DEBUG("close name: {}, ptr: {:p}, refCount: {} {}", tmp, (char*)head, refCount, ref);
    }
}

int ShmLock(void* shm)
{
    if (!shm) {
        HCCL_VM_ERROR("shm is nullptr");
        return -1;
    }

    ShmHead* head = (ShmHead*)GetShmHead(shm);
    while (1) {
        uint32_t expected = 0;
        uint32_t desired = ToLe32(1);

        if (__sync_bool_compare_and_swap(&head->lock, 0, desired)) {
            break;
        }
        sched_yield();
    }
    return 0;
}

int ShmUnlock(void* shm)
{
    if (!shm) {
        HCCL_VM_ERROR("shm is nullptr");
        return -1;
    }

    ShmHead* head = (ShmHead*)GetShmHead(shm);
    __sync_lock_release(&head->lock);
    return 0;
}
