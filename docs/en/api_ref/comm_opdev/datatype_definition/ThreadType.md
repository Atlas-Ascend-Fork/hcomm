# ThreadType

<!-- md-trans-meta sourceCommit=116f922dd98f0df62ded5809dd233e6fb44e03f8 translatedAt=2026-12-07T12:26:59.430Z pushedAt=2026-12-18T03:12:45.421Z nl=2 -->

## Description

Enumeration of thread types.

## Prototype

```c
typedef enum {
    THREAD_TYPE_INVALID = -1,   /* Invalid thread type. */
    THREAD_TYPE_TS = 0,         /* TS thread. */
    THREAD_TYPE_CPU = 1,        /* Host CPU thread. */
} ThreadType;
```
