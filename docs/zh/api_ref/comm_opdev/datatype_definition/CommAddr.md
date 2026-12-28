# CommAddr

## 功能说明

通信设备地址描述结构体，支持IPv4、IPv6、ID、EID和GID（Global Identifier，全局标识符，RoCE网络中用于标识协议地址）地址类型。

## 定义原型

`hca_name`为HCA（Host Channel Adapter，主机通道适配器，即网卡设备）名称，`gid_index`为该HCA下的GID索引。

```c
#define COMM_ADDR_EID_LEN 16U
#define HCOMM_HCA_NAME_MAX_LEN 64U       /* hca_name最大长度，包含结尾'\0' */
#define HCOMM_HCA_NAME_GID_INDEX_MAX_LEN 128U    /* "hca_name:gid_index"最大长度，包含结尾'\0' */

#pragma pack(push, 4)
typedef struct {
    CommAddrType type;         /* 通信地址类别 */
    union {
        uint8_t raws[36];      /* 通用数据 */
        struct in_addr addr;   /* IPv4地址结构 */
        struct in6_addr addr6; /* IPv6地址结构 */
        uint32_t id;           /* 标识 */
        uint8_t eid[COMM_ADDR_EID_LEN];  /* EID地址类型 */
        const char *hcaNameGidIndex;     /* GID地址串"hca_name:gid_index" */
    };
} CommAddr;
#pragma pack(pop)
```

## 字段说明

| 字段 | 类型 | 描述 |
| --- | --- | --- |
| type | CommAddrType | 通信地址类别。 |
| raws | uint8_t[36] | 通用原始数据，保持36字节。 |
| addr | struct in_addr | IPv4地址。 |
| addr6 | struct in6_addr | IPv6地址。 |
| id | uint32_t | ID地址。 |
| eid | uint8_t[COMM_ADDR_EID_LEN] | EID地址。 |
| hcaNameGidIndex | const char* | GID地址串，格式为`hca_name:gid_index`。 |

## 约束说明

- `CommAddr`通过`#pragma pack(4)`强制4字节对齐，保持**40字节大小、4字节对齐**；`EndpointDesc`保持**160字节大小、4字节对齐**。
- 在64位系统上，`const char *hcaNameGidIndex`位于结构体偏移4字节处，为4字节对齐，**不是8字节对齐**；禁止取`&commAddr.hcaNameGidIndex`传给按8字节对齐访问的接口。
- `hcaNameGidIndex`为借用指针，`CommAddr`不拥有字符串，拷贝`CommAddr`不会深拷贝字符串；调用方必须保证字符串生命周期覆盖`CommAddr`的所有使用方。
- GID字符串必须以`'\0'`结尾，且长度（包含`'\0'`）不超过`HCOMM_HCA_NAME_GID_INDEX_MAX_LEN`（128字节，即最多127个可见字符）；解析时从指针开始读，遇到`'\0'`或读满128字节停止，未在限长内遇到`'\0'`视为非法。空字符串视为非法。
- GID字符串中`hca_name`部分长度（包含`'\0'`）不超过`HCOMM_HCA_NAME_MAX_LEN`（64字节，即最多63个可见字符），`gid_index`为十进制数字，范围0~4294967295。
- 写入GID地址前应先将`CommAddr`清零，再设置`type=COMM_ADDR_TYPE_GID`与`hcaNameGidIndex`，避免union尾部脏字节导致比较结果不确定。
