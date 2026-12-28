# HcommResult

<!-- md-trans-meta sourceCommit=f4a012006fa6db7f411cea08c4dbd055d4da52bd translatedAt=2026-12-07T12:24:55.343Z pushedAt=2026-12-18T03:12:45.418Z nl=2 -->

## Description

Return value type of the HCOMM basic communication APIs.

## Prototype

```c
typedef int32_t HcommResult;

typedef enum {
    HCOMM_SUCCESS = 0,              /**< success */
    HCOMM_E_PARA = 1,               /**< parameter error */
    HCOMM_E_PTR = 2,                /**< empty pointer */
    HCOMM_E_MEMORY = 3,             /**< memory error */
    HCOMM_E_INTERNAL = 4,           /**< internal error */
    HCOMM_E_NOT_SUPPORT = 5,        /**< not support feature */
    HCOMM_E_NOT_FOUND = 6           /**< not found specific resource */
} HcommResultDef;
```

## Description

HcommResult is of the int32_t type. The API returns **0** on success and other values on failure.
