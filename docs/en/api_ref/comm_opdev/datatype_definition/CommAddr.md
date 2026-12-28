# CommAddr

<!-- md-trans-meta sourceCommit=6868a2fb0358ec7039983859babc22afccdaf727 translatedAt=2026-12-07T12:20:23.584Z pushedAt=2026-12-18T03:12:45.410Z nl=2 -->

## Description

Communication device address description structure.

## Prototype

```c
#define COMM_ADDR_EID_LEN 16U
typedef struct {
    CommAddrType type;         /* Communication address type. */
    union {
        uint8_t raws[36];      /* Generic data. */
        struct in_addr addr;   /* IPv4 address structure. */
        struct in6_addr addr6; /* IPv6 address structure. */
        uint32_t id;           /* Identifier. */
        uint8_t eid[COMM_ADDR_EID_LEN];  /* EID address type. */
    };
} CommAddr;
```
