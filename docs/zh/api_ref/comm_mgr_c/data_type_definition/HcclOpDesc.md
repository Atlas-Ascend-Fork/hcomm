# HcclOpDesc

## 功能说明

用于描述AI CPU运行核函数时的算子信息，包含算子类型、名称和通信相关参数。该结构体用于HCCL内置通信算子场景，支持Send、Receive和集合通信任务的描述。

## 定义原型

```c
typedef enum {
    HCCL_OP_DESC_TYPE_P2P = 1,
    HCCL_OP_DESC_TYPE_COLL = 2,
    HCCL_OP_DESC_TYPE_INVALID = UINT32_MAX
} HcclOpDescType;

typedef struct {
    CommAbiHeader header;
    HcclOpDescType opDescType;
    char opName[HCCL_OP_DESC_OP_NAME_MAX_LEN];
    union {
        uint8_t raws[76];
        HcclOpP2pDesc p2p;
        struct {
            HcclCMDType cmdType;
            void* unfoldStream;
        } coll;
    };
} HcclOpDesc;
```

## 参数说明

- **header**：ABI头部，包含版本等信息。类型定义请参见[CommAbiHeader](../../comm_opdev/datatype_definition/CommAbiHeader.md) 。
- **opDescType**：算子描述类型，类型为HcclOpDescType。HCCL_OP_DESC_TYPE_P2P（1）对应p2p成员，HCCL_OP_DESC_TYPE_COLL（2）对应coll成员，HCCL_OP_DESC_TYPE_INVALID（UINT32_MAX）表示无效类型。
- **opName**：算子名称，最大长度为256字节（HCCL_OP_DESC_OP_NAME_MAX_LEN）。
- **raws**：原始数据，用于通用场景，长度76字节。
- **p2p**：Send和Receive通信任务的描述参数，类型定义请参见[HcclOpP2pDesc](./HcclOpP2pDesc.md)，作为联合体成员与raws共用76字节空间。
- **coll**：集合通信任务的描述参数，作为联合体中的结构体成员与raws共用76字节空间。其cmdType成员指定通信命令类型，unfoldStream成员指定展开流。

opDescType的类型调整不改变该结构体的布局和大小。

## 相关常量

```c
const uint32_t HCCL_OP_DESC_OP_NAME_MAX_LEN = 256;  // 算子名称最大长度
const uint32_t HCCL_OPDESC_VERSION = 2;           // 当前结构体版本
```
