# ThreadConfig

<!-- md-trans-meta sourceCommit=a57bbb7c84cf7d78594ed8482fdf8407a1235e7a translatedAt=2026-12-07T12:25:58.085Z pushedAt=2026-12-18T03:12:45.420Z nl=2 -->

## Description

Thread configuration structure used to configure the number of synchronization resources per thread.

## Prototype

```c
typedef struct {
    CommAbiHeader header;              /* ABI header containing version and other information. */
    uint16_t notifyNumPerThread;       /* Number of synchronization resources (Notify) in each communication thread. */
    uint8_t reserved[14];              /* Reserved field. */
} ThreadConfig;
```

## Member Description

| Member | Description |
| --- | --- |
| header | ABI header containing version and other information. For the definition of the CommAbiHeader type, see [CommAbiHeader](CommAbiHeader.md). |
| notifyNumPerThread | Quantity of synchronization resources (Notify) in each communication thread, ranging from 0 to 65535 (uint16 field width). The actual available quantity is determined by underlying resources (notify creation, device memory, etc.), and no software upper limit is imposed on the total quantity of synchronization resources across all threads in a communicator. |
| reserved | Reserved field. |
