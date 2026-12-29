# HcclOpDesc

<!-- md-trans-meta sourceCommit=2b912e7d2b105735579276a63a51364890c56788 translatedAt=2026-09-28T06:38:51.698Z pushedAt=2026-09-28T08:28:18.384Z -->

## Description

Describes the operator information when the AI CPU runs a kernel function, including the operator type, name, and communication-related parameters. This structure is used in HCCL built-in communication operator scenarios and supports the description of Send, Receive, and collective communication tasks.

## Prototype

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

## Parameters

- **header**: ABI header, which contains information such as the version. For the type definition, see [CommAbiHeader](../../comm_opdev/datatype_definition/CommAbiHeader.md).
- **opDescType**: operator description type, of type **HcclOpDescType**. **HCCL_OP_DESC_TYPE_P2P** (1) corresponds to **p2p**, **HCCL_OP_DESC_TYPE_COLL** (2) corresponds to **coll**, and **HCCL_OP_DESC_TYPE_INVALID** (**UINT32_MAX**) indicates an invalid type.
- **opName**: operator name, with a maximum length of 256 bytes (**HCCL_OP_DESC_OP_NAME_MAX_LEN**).
- **raws**: raw data used in general scenarios, with a length of 76 bytes.
- **p2p**: description parameters of Send and Receive communication tasks. See [HcclOpP2pDesc](./HcclOpP2pDesc.md) for the type definition. As a union member, it shares the 76-byte space with raws.
- **coll**: description parameters of collective communication tasks. It is a structure member in the union and shares the 76-byte space with raws. Its **cmdType** member specifies the communication command type, and **unfoldStream** specifies the expansion stream.

The type change of **opDescType** does not change the layout or size of this structure.

## Related Constants

```c
const uint32_t HCCL_OP_DESC_OP_NAME_MAX_LEN = 256;  // Maximum length of the operator name.
const uint32_t HCCL_OPDESC_VERSION = 2;             // Current structure version.
```
