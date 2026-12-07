# 根据失败现场定位

保留全部 rank 的退出顺序、首个 CUDA/NCCL 错误、真实 world size 和 node report。运行 `python3 scripts/skillctl.py diagnose --log path/to/rank.log`，输出 evidence 文件名/行号、可能根因、其他原因、最小验证、修复、副作用及回归。文本匹配是排查起点。没有足够证据时输出 INSUFFICIENT_EVIDENCE。

|现象|最先取得的区分性证据|回归范围|
|---|---|---|
|CUDA 不可见或版本错误|相同分配内的 nvidia-smi、设备文件、加载的 libcuda/libcudart、目标 release notes|L1 初始化、真实 kernel|
|undefined symbol 或扩展编译失败|扩展 ldd、编译器、wheel 架构、torch 路径、第一条编译错误|新镜像和实际算子前后向|
|DeepSpeed 首次编译|所需 op 名、构建标志、wheel 内容和运行日志|冷缓存实际算子|
|超时、hang 或低带宽|首退 rank、最后完成的 collective、bootstrap 地址、数据通道 NET 日志、同拓扑基准|L2/L3 正确性及吞吐，必要时 L5|
|显存不足或 GPU 利用率低|每设备进程数、实际序列长度、DataLoader 和 I/O 时间、通信等待|实际 batch/形状短跑|
|节点异常|跨节点镜像/库/驱动差异、GPU UUID 对应 ECC/链路|重新分配和全节点一致性|
|保存或恢复失败|每个分片、写权限、inode、并行布局、优化器步数|新目录保存，重建模型和优化器，恢复后更新|

如果诊断需临时使用 TCP 进行对照，将该次运行标记为 workaround，并保存原始配置。对没有达到目标 transport 的结果维持阻断。修复后用原目标重新检查，记录用户体验上的副作用，例如新镜像分发成本、重启中断和改变 batch 导致的优化轨迹变化。

