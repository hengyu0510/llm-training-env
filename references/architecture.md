# 配置、分层与缓存

`cluster.yaml` 为目标配置。Schema 拒绝未知字段，加载器拒绝重复键。可以提供部分 YAML；空值保留为 unknown，默认项从 assets/cluster.yaml 补齐。用户显式填入的值标为 user_provided，模板默认值为 recommended_default。配置中的内联认证信息会被拒绝。project_root 相对 cluster.yaml；锁、存储、缓存等路径以 project_root 为起点。入口和自定义验证模块以相对于项目的路径保存，部署时各节点看到相同绝对挂载。物理机 hostname 需与 node_list 精确匹配。

只有显式指定目标节点采样 `--discovered node.json` 时才用实测值补空。CPU 核数为有效 cpuset 内核数；NVML 设备计数描述采样环境。MIG、受限 cgroup 或容器下的设备数可能与整机不同，分配级验证使用实际 rank 到 UUID 的映射。多个 GPU 型号或架构需按同类池拆分验收。裸机/容器 CUDA runtime/torch 编译版本分别采样，登录节点的 nvcc 不决定训练镜像版本。

|变更层|由谁持有与何时变化|有效证据和复验|
|---|---|---|
|集群|管理员管理 driver、内核、OFED、时钟、网络、NUMA、文件系统|每节点新采样、CUDA 兼容矩阵、L1–L3、目标分配|
|镜像|集中构建低频 CUDA、NCCL、torch 与自定义 wheel|OCI digest、平台、重依赖锁、实际目标算子|
|应用|维护者更新 uv 项目、约束、lock|求解结果、安装后解释器与包路径、受保护文件哈希、L1/L4|
|实验|代码、训练参数、优化器、数据版本和 checkpoint|Git 与配置快照，L4 和目标短跑；新增 ABI 扩展则返回镜像层|

**缓存部署**。在构建机使用 BuildKit layer/cache mount、uv cache 和经校验的 wheelhouse，分发同一份产物。计算节点断网运行；提前按版本和 dataset manifest 分发 Hugging Face 数据和模型。只读数据放共享盘，热数据按节点复制到本地 NVMe，对比摘要后再启动。为 HF_HOME、UV_CACHE_DIR、TORCH_EXTENSIONS_DIR、TRITON_CACHE_DIR 和 Inductor 设置容量、属主和隔离路径。高频共享目录的锁语义取决于文件系统，先在两节点验证。checkpoint、最终日志和元数据留在持久化卷。清理输出、缓存需另行授权。

编译 C++/CUDA 扩展时锁定 ABI 和目标 SM，集中生产 wheel。Triton JIT、Inductor 或形状相关编译需根据目标 dtype、序列长度和 GPU 预热、记录首次/后续耗时、缓存文件及实际执行路径。更换 driver、torch、工具链、设备架构或已编译代码后切换缓存命名空间。训练期间禁止运行安装器和解析器。

**采样范围**。discover_env.sh 只读 sysfs、进程允许列表、系统工具及显式项目标记。节点证据包括 GPU 和 PCI 设备、拓扑及 NIC 速率、RDMA 端口 link layer、verbs、驱动模块、MIG/ECC、调度器分配、挂载空间及 inode。工具缺失会留空；宿主机看到的 peermem 或 DMA-BUF 能力需要容器内实际 GDR 路径佐证。TCP 可在完全没有 RDMA 设备时通过。线程数以可用 cpuset / 本地 worker 数为起点，根据 nvidia-smi topo 与 NUMA 实际布局调整绑核，同时给 DataLoader 和通信线程保留 CPU。


## 目标资源与节点证据

可选资源目标表示每个节点或设备的**最低可用容量**。cpu_cores_per_node 使用分配中可调度的逻辑 CPU 数。在每节点作业容器或节点 launcher 范围采样；单个 per_gpu worker 的 cpuset 只描述该 task。memory_per_node 取 /proc/meminfo 的 MemTotal 与可读 cgroup v1/v2 各级内存上限的较小值。隐藏的 cgroup 限额需在实际作业容器内复测。gpu_memory 按节点中最小可见 GPU 的 nvidia-smi memory.total 比对，单位 MiB。MIG 分区容量和软件保留显存应在实际分配中核验。配置请带单位，例如 500 GiB 或 75 GB；GiB 是 2³⁰ 字节，GB 是 10⁹ 字节。字段留空时保留观测值，避免把整机容量强加给小型作业。[NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

nic_link_speed 表示每条选定链路的**标称位速率下限**，如 200 Gb/s（十进制；每秒字节吞吐另见带宽基线）。IB/RoCE 读取已选 HCA 活动端口的 sysfs rate、link_layer、PCI/NUMA、GID 对应的 netdev；TCP 核验 socket_interfaces 对应的 sysfs speed（Mbit/s）。没有可核验的接口、速率或站点 rail 映射时，相关显式要求产生 NOT_RUN。端口数只能给出物理 rail 数的上界。若提供 num_network_rails，用站点拓扑制作 JSON 映射，如 `{"mlx5_0:1":"fabric-a","mlx5_1:1":"fabric-b"}`，按各节点实际接线传给 discover_env.sh --rail-map；TCP 键使用网卡名。相同 rail 标识仅计一次。在 L3/L5 核验真实通信路径与带宽。

verbs_devices 关联 sysfs HCA 和 /dev/infiniband/uverbs* 当前用户读写可见性，cgroup 策略仍需在作业中实际打开设备确认。DMA-BUF 采样只读开放内核模块信息、统计目录可见性和 libibverbs 注册符号。相应 host 检查衡量前置条件；目标分配中的 GPU 内存注册和实际 GDR 数据路径需要独立验收。统计目录缺失可来自内核配置或权限；DMA-BUF 检查不需要加载 peermem。master_route 记录解析出的 rendezvous IP 及内核路由选择；NTP/Chrony 提供跨主机日志时间对齐证据。Pod 的服务 DNS 和路由在集群网络上下文内验证。核验 2026-12-06。[NVIDIA GPUDirect RDMA prerequisites](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-rdma.html)

在不同驱动或运行时组件可能共存的节点池，可附加每个节点的**实际容器解释器**证据。按既有授权，在固定镜像、实际设备映射和相同锁文件挂载中，用 training_python 运行 scripts/fingerprint.py --config RESOLVED --node HOST_REPORT --in-training-runtime --report-dir NODE_OUTPUT。回到对应节点的宿主环境，重新执行 scripts/discover_env.sh --config RESOLVED --runtime-fingerprint NODE_OUTPUT/environment_fingerprint.json 并汇总。若一台节点附带该证据，则所有目标节点都要提供；软件摘要、镜像、锁、保护包、解释器、PyTorch、CUDA 和 NCCL 必须匹配。实例 UUID 和 hostname 归属节点记录。可解释的 OS/cpuset 差异需审阅，驱动或 GPU 架构异构时按兼容池分别验收。运行时指纹不替代预检实际算子和 rendezvous 验证。
