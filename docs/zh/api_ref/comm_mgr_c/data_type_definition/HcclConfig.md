# HcclConfig

## 功能说明

定义集合通信相关配置。

## 定义原型

```c
typedef enum {
    HCCL_DETERMINISTIC = 0, /* 0: non-deterministic, 1: deterministic, 2: strict(order-preserving) */
    HCCL_CONFIG_RESERVED
} HcclConfig;
```

## 参数说明

- HCCL_DETERMINISTIC：是否开启确定性计算。

  - 0：不开启确定性计算。
    <!-- npu="960,950" id1 -->
    - 但就算设置了0，以下产品归约类通信算子仍使用确定性计算：
      <!-- npu="960" id2 -->
      - Ascend 960DT系列产品
      <!-- end id2 -->
      <!-- npu="950" id3 -->
      - Ascend 950PR&950DT系列产品
      <!-- end id3 -->
    <!-- end id1 -->
  - 1：开启确定性计算。
  - 2：开启保序功能，不支持以下产品：
    <!-- npu="310p" id4 -->
    - Atlas推理系列产品
    <!-- end id4 -->
    <!-- npu="910" id5 -->
    - Atlas训练系列产品
    <!-- end id5 -->

    各产品支持的算子和使用约束请参见[HCCL_DETERMINISTIC](https://gitcode.com/cann/hccl/blob/master/docs/zh/user_guide/hccl_env/HCCL_DETERMINISTIC.md)。

- HCCL_CONFIG_RESERVED：预留参数。
