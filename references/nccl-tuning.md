# NCCL 运行路径与测量

先确认分配的 rank、GPU 映射、GPU−NIC 距离、各 rail 活动端口及 CPU 绑定，再选择网络。IB 验证 InfiniBand link layer，RoCE 验证 Ethernet link layer 上的 active verbs port，TCP 使用 IP 接口。按节点可见设备使用精确匹配，如 shell 值 `'=mlx5_1:1'`。rendezvous 地址用于初始会合，collective 另有数据通道。保留 NCCL 自动算法、协议、GID 选择；具体固件和插件可能改变日志格式。参见 assets/env.sh.template 中变量设置及其适用条件。[NCCL 2.32.3 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

日常 NCCL_DEBUG 使用 WARN。collective probe 临时使用 INFO/INIT,NET，按 hostname 和 pid 拆分日志。跨节点验收读取 channel 的 `via NET/IB/...` 或 `via NET/Socket/...`；即便成功发现 HCA、bootstrap 使用 socket，也必须取到数据通道证据。要求 GDR 时读取 GDRDMA 标记。若目标版本或第三方网络插件不提供此格式，默认阻断，按该版本官方日志或计数器审阅后扩展解析和测试。网络环境变量支持程度按实际镜像里的 NCCL 校核；GDR、P2P 或算法的临时降级单列为 workaround 并重复测量。

**官方工具。** 针对目标镜像及 MPI 版本，从固定 nccl-tests commit 构建。多机使用 `make MPI=1 MPI_HOME=... CUDA_HOME=... NCCL_HOME=...`，集群必须有兼容的 MPI launcher 和 GPU 映射。配置 nccl_tests_dir 可在单机多卡 probe 中自动运行官方 all_reduce_perf、all_gather_perf、reduce_scatter_perf。多机通过审核过的同一镜像与 Open MPI 运行下面的独立工具；只在分配的节点及批准的卡数上运行。命令先输出计划，随后由获得授权的操作者执行。程序检查实际 rank inventory、返回码和错误计数，保留原始含 algbw/busbw 的表格。PyTorch fallback 在统一 launcher 中验证单机、双机和目标节点。两个路径的计时定义不同，分别留基准。[NVIDIA nccl-tests](https://github.com/NVIDIA/nccl-tests)

```bash
scripts/check_nccl.sh --bin-dir "$NCCL_TESTS_BIN" --nodes "$NODE_A" "$NODE_B" --gpus-per-node 2 --report-dir "$R/mpi-test" --dry-run
scripts/check_nccl.sh --bin-dir "$NCCL_TESTS_BIN" --nodes "$NODE_A" "$NODE_B" --gpus-per-node 2 --report-dir "$R/mpi-test" --timeout 120 --authorize-gpu
```

**性能判读。** PyTorch 以固定大小运行三种正确性断言（all-reduce、all-gather、reduce-scatter），各 rank 保存预热后五次延迟中位数、十进制 alg/bus GB/s。以每个消息的最慢 rank 同历史同配置 cluster 比较；小消息同时关注延迟。bandwidth_baseline_path 的 JSON 包含 benchmarks 数组，每行含 nodes、gpus_per_node、network_backend、gpu_architecture、nic_link_speed、num_network_rails、op、bytes、min_bus_GBps；阈值来自健康集群，保留原始日志及拓扑。每种 collective 和消息大小都需要唯一一行，按此前 rank 记录的 bytes 建表。改变拓扑、NIC、rails、rank 数或消息大小应换基线。缺失性能参考会给出 WARN 和原始数据；正确性失败始终 FAIL。

**超时。** rendezvous_timeout_seconds 约束启动会合；PyTorch 的 collective_timeout_seconds 在 init_process_group(timeout=timedelta(...)) 中生效；IB verbs timeout 是 HCA 级机制，仅在站点网络团队核实 fabric 参数后调整；作业总超时由 test_timeout_seconds 或 walltime 控制。排障时同步收集所有 ranks 的退出顺序、NCCL/debug 证据、链路错误计数和调度事件。[PyTorch Distributed](https://docs.pytorch.org/docs/stable/distributed.html)

官方资料核验于 2026-12-06。镜像中的 PyTorch、NCCL、CUDA 和 nccl-tests commit 决定实际 API、变量及日志语义；本机未取得目标集群通信测量。

expected_bandwidth 的单位为十进制 GB/s，针对目标规模下最大已测消息的 all-reduce 最慢 rank bus bandwidth。配置该值需要一份相同拓扑的基线；其他消息和 collective 分别使用基线中的 min_bus_GBps。

运行时读取训练镜像实际链接的 NCCL 版本，检查 DEBUG_FILE 和 DEBUG_SUBSYS 的引入版本。2.20.3 的官方文档明确列出设备精确匹配语法；对于更早版本，若配置了精确筛选，需先从对应版本手册核实并在 compatibility_review 中记录 nccl_exact_match_version。核验日期 2026-12-06。[NCCL 2.20.3 归档手册](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2205/user-guide/docs/env.html)
