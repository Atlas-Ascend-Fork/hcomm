# EndpointDesc

## 功能说明

定义Endpoint描述类型结构体。

## 定义原型

```c
typedef struct {
    CommProtocol protocol;  /* 通信协议 */
    CommAddr commAddr;      /* 通信地址 */
    EndpointLoc loc;        /* Endpoint的位置信息 */
    union {
        uint8_t raws[52];   /* 通用数据 */
    };
} EndpointDesc;
```

## 约束说明

- `EndpointDesc`大小为160字节，按4字节对齐。
- `commAddr`支持`COMM_ADDR_TYPE_GID`（数据面GID地址）；GID字符串为借用指针，拷贝`EndpointDesc`不会深拷贝字符串，字符串生命周期须覆盖使用方；具体约束参见[CommAddr](CommAddr.md)。
