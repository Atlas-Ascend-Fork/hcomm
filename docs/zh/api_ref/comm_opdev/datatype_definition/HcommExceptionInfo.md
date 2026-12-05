# HcommExceptionInfo

## 功能说明

task exception异常信息结构体，Host/Device两侧回调共用一套定义：

- **Host场景**（经[HcommExceptionRegisterCallback](../control_plane_api/basic_resource_mgmt/HcommExceptionRegisterCallback.md)注册的回调收到）：由跨设备事件载荷组装，仅header/thread/taskId/retCode/deviceId为有效信息，channel/rsvd/expandInfo为无效值（expandInfo.type为HCOMM_EXCEPTION_INVALID）。
- **Device场景**（Device侧注册的本地回调收到）：由CQE异常检测路径组装，携带完整信息（expandInfo含设备侧错误详情）。

## 定义

```c
typedef struct tagHcommExceptionInfo {
    CommAbiHeader header;                  /* Host场景：含magicWord/version/size校验；Device场景：无效值0 */
    uint64_t thread;                       /* Host场景：HcommThreadAlloc返回的线程句柄，调用方反查业务上下文的key；
                                              Device场景：Device侧线程对象地址 */
    uint64_t channel;                      /* Host场景：无效值0；Device场景：0 */
    uint32_t taskId;                       /* 出错任务ID */
    uint32_t retCode;                      /* 错误码（已换算为HcclResult口径） */
    uint32_t deviceId;                     /* Host场景：发送方设备ID，调用方按此定位异常设备；
                                              Device本地分发场景：无效值0 */
    uint8_t rsvd[36];                      /* 预留 */
    HcommExceptionExpandInfo expandInfo;   /* Host场景：无效值（type为HCOMM_EXCEPTION_INVALID）；
                                              Device场景：设备侧错误详情（当前支持STARS类型） */
} HcommExceptionInfo;
```

### HcommExceptionExpandInfo（expandInfo字段类型）

```c
typedef enum tagHcommExceptionExpandType {
    HCOMM_EXCEPTION_INVALID = -1, /* 未携带设备侧详情 */
    HCOMM_EXCEPTION_STARS,        /* STARS异常详情 */
    HCOMM_EXCEPTION_ROCE,         /* 预留 */
    HCOMM_EXCEPTION_URMA,         /* 预留 */
} HcommExceptionExpandType;

typedef struct tagStarsExDetailInfo {
    uint32_t starsErrcode;
    uint8_t sqeType;
    uint8_t statusMerged;
    uint8_t rsvd[122];
} StarsExDetailInfo;

typedef struct tagHcommExceptionExpandInfo {
    HcommExceptionExpandType type;
    union {
        StarsExDetailInfo starsInfo;
    } detail;
} HcommExceptionExpandInfo;
```

| expandInfo字段 | 类型 | Host场景有效性 | 描述 |
| --- | --- | --- | --- |
| type | HcommExceptionExpandType | 无效值 | 异常详情类型。Host场景恒为`HCOMM_EXCEPTION_INVALID`；Device场景为`HCOMM_EXCEPTION_STARS`（当前唯一支持的详情类型）。 |
| detail.starsInfo | StarsExDetailInfo | 无效值 | STARS异常详情（仅Device场景type为`HCOMM_EXCEPTION_STARS`时有效）：`starsErrcode`为STARS错误码，`sqeType`为SQE类型，`statusMerged`为状态码合并值。 |

## 字段说明

| 字段 | 类型 | Host场景有效性 | 描述 |
| --- | --- | --- | --- |
| header | [CommAbiHeader](CommAbiHeader.md) | 有效 | ABI校验头，含magicWord/version/size。 |
| thread | uint64_t | **有效** | 线程定位key：Host场景为`HcommThreadAlloc`返回给调用方的句柄值，可直接与调用方持有的句柄比对。 |
| taskId | uint32_t | **有效** | 出错任务ID。 |
| retCode | uint32_t | **有效** | 错误码，HcclResult口径。 |
| deviceId | uint32_t | **有效** | 发送方设备ID。 |
| channel/rsvd/expandInfo | - | 无效值 | 预留或Device侧专用字段，Host场景不应读取。 |

## 约束说明

- 结构体初始化应使用[HcommExceptionInfoInit](../control_plane_api/basic_resource_mgmt/HcommExceptionInfoInit.md)完成，由其统一填充ABI校验头（magicWord/version/size），避免手工拼装校验头导致版本漂移。
- 结构体定义位于`hcomm/hcomm_exception.h`，Host/Device两侧共用，后续版本字段可能随功能演进而扩展。
- 回调收到的`exceptionInfo`指针指向HCOMM内部分发期的栈上快照，**回调返回后即失效**，调用方不得保存该指针或跨回调使用；如需留存，请在回调内拷贝所需字段值。
