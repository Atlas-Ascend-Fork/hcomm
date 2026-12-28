# get_local_rank_size

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- Atlas推理系列产品：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：支持
<!-- end id6 -->

## 功能说明

获取group内device所在服务器内的local rank数量。

## 函数原型

```python
def get_local_rank_size(group="hccl_world_group")
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| group | 输入 | String类型，最大长度为128字节，含结束符。<br>group名称，如果用户不配置此参数，默认为“hccl_world_group”。 |

## 返回值

int类型，返回device所在服务器内的local rank数量。

## 约束说明

- 必须在集合通信初始化完成之后调用。
- 调用该接口的rank必须在当前接口入参group定义的范围内，不在此范围内的rank调用该接口会失败。
- [create_group](create_group.md)完成之后，调用此API获取本group的local rank数量。
- 如果传入"hccl_world_group"，返回world_group的local rank数量。

## 调用示例

```python
from hccl.manage.api import create_group
from hccl.manage.api import get_local_rank_size
create_group("myGroup", 4, [0, 1, 2, 3])  
localRankSize = get_local_rank_size("myGroup")
```
