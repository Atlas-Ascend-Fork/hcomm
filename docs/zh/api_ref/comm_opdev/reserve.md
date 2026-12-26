# 预留接口

本章节列出的接口均为预留接口，后续可能存在变更，暂不推荐开发者使用。

## CCU API

### 控制面接口

| 接口名 | 接口功能 |
| ---- | ---- |
| HcommCcuCascCntAlloc | 申请一个级联计数器（Cascade Counter），返回其句柄。 |
| HcommCcuCascCntGetMem | 获取级联计数器块对应的内存区域的起始地址和大小，供Host端组装LocalAddr/RemoteAddr使用。 |
| HcommCcuGetRmtMemToken | 查询对端rank指定内存区域的CCU硬件可访问的内存Token，经channel带外交换获取。 |

### 数据面接口

| 接口名 | 接口功能 |
| ---- | ---- |
| ChannelIdGet | 输入ChannelHandle，返回对应的channel ID的值。 |
| CascCntWait | 等待cntHandle对应CascadeCounter收齐（该组totalCounter与期望目标值相等），收齐前阻塞程序继续执行。 |
| CascCntClear | 将本端cntHandle对应的级联计数器的一组寄存器清零，以便下一轮收齐；完成后按 mask 置位event的对应位。 |
| WriteVarAtomicAdd | 向远端级联计数器的指定输入计数器（inCounter）原子加 addValue 值，完成后按 mask 置位event的对应位。 |
| WriteWithCascCntInc | 向远端内存写入一段数据，同时向指定远端输入计数器（inCounter）原子加本次写入的字节数。 |
| LoadAddImm | 表读取接口，以array中连续Variable为一维表，取出第offset项并加上立即数immAddValue，写入dst。 |
| AddImmStore | 表写入接口，以array中连续Variable为一维表，向第offset项写入`src + immAddValue`。 |
