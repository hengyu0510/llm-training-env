# 多机启动与作业边界

本页的命令从 Skill 根目录运行。使用项目或集群既有的授权控制。控制端需要 Python、PyYAML、jsonschema，容器内的 worker 使用已核验的 `training_python`。

## 启动合同

1. 由协调端生成候选计划。四个后端使用同一份 resolved_config.json；训练参数数组按原有边界进入项目 Python 入口。预检只接受内置 GPU 探针和 L5 指定的项目测试。
2. 核对计划中的主机、总 GPU 数、入口、容器 digest、时限和持久目录。分配 GPU 和执行计划是两项有副作用的操作，按当前用户授权执行。
3. `--authorize-validation` 用于指定范围的探针，`--authorize-training` 用于当前授权的训练。多机、Slurm 与 K8s 还需配置允许提交。正式训练前重算 L5 证明、Git 状态、依赖、分配及新鲜度；每个实际 worker 对照验收时该节点上对应 local rank 的 GPU UUID。
4. 协调端在 report-dir 下创建唯一 llm-* 目录并保存 plan.json、launch_state.json、resolved_config.json、run_meta.json。生产作业应将报告目录放在项目代码树外、可持久写入的位置。Slurm/SSH 使用各节点相同绝对路径的共享卷；Docker、Apptainer、Pyxis 显式挂入代码、Skill、数据、报告及输出。K8s 需要可从宿主协调端和 Pod 同时访问的 PVC。训练入口读取 RANK、LOCAL_RANK、WORLD_SIZE、MASTER_ADDR、MASTER_PORT；还可读取 LLM_RESOLVED_CONFIG、LLM_RUN_ID 和 LLM_COLLECTIVE_TIMEOUT_SECONDS。项目在 init_process_group 中应用 timeout。
5. 从进程退出码和每 rank 证据判断成败。Ctrl-C 会取消本次作业并保留已写日志。退出 0 表示完成或计划成功，2 表示配置/能力/门禁问题，124 表示超时，130 表示中断；worker 非零退出透传。Job 级资源释放由调度器负责。

```bash
python3 scripts/launch.py --config reports/resolved_config.json --report-dir reports --dry-run
python3 scripts/launch.py --config reports/resolved_config.json --report-dir reports --authorize-training
```

节点名用调度器、主机报告和 SSH/config 都认可的规范名称，按 Slurm allocation 顺序排列。以作业范围申请的 GPU 列表作为唯一设备分配。单节点和 SSH 上的 Docker 使用显式 docker_gpu_devices（数组或以主机名索引的数组），也支持已分配的 CUDA_VISIBLE_DEVICES。使用 `--pull=never`，提前按 digest 分发。Apptainer 的 runtime_image_path、runtime_image_sha256 与 runtime_image_source_digest 分别来自实际 SIF、其 SHA256 和已验证的来源 manifest；每个执行节点启动前流式核验文件。离线 Pyxis 采用相同流程分发 SquashFS。生产启动时不得用临时 tag 重新打包。 [Apptainer exec 1.6](https://apptainer.org/docs/user/latest/cli/apptainer_exec.html)

## Slurm

在现有 allocation 中调用生成的 launchers/slurm.sh。协调端读取 SLURM_JOB_ID、SLURM_JOB_NODELIST，通过 scontrol 展开并核对节点。核对 partition/account，探测 srun --help 中的 Pyxis 选项。Pyxis 可在获准访问 registry 且部署的 Enroot 支持 digest URI 时使用 registry#repo:tag@sha256 引用。旧版本使用已核验的本地 SquashFS。Apptainer 模式调用 srun apptainer exec --nv；集群需要在每个计算节点提供相同的 SIF 和挂载点。 [Pyxis](https://github.com/NVIDIA/pyxis) · [Enroot image parser](https://github.com/NVIDIA/enroot/blob/main/src/docker.sh)

| slurm_layout | 每节点 Slurm task | 派生 worker | rank 来源 |
|---|---:|---|---|
| per_node | 1 | torch.distributed.run 产生 G 个进程 | torchrun 提供 RANK/LOCAL_RANK |
| per_gpu | G | 每个 task 直接 exec 一个入口 | SLURM_PROCID、SLURM_LOCALID、SLURM_NODEID |

本实现为两种布局均请求每节点 G 张 GPU 和 --gpu-bind=none。per_gpu 的 LOCAL_RANK 直接索引本节点的可见 GPU；要求所有本节点任务看到完整有序的分配。站点若强制单卡可见，选择 per_node 或开发并验证站点专用映射。SLURM_JOB_CPUS_PER_NODE 用于计算 --cpus-per-task，CPU affinity 决定实际线程预算。Slurm 的 stdout/stderr 路径含节点名和 task ID；torchrun 的 workers/ 目录区分每个 rank 及重启次数。 [Slurm srun](https://slurm.schedmd.com/srun.html) · [PyTorch torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html)

## Kubernetes

实现使用 Kubeflow Training Operator v1.9.0 的 kubeflow.org/v1 PyTorchJob。spec.nprocPerNode 指明本地 GPU 数。每个 Pod 运行一个节点协调器，后者调用一次 torchrun。Master 占一个副本，Worker 占 N−1 个副本。主服务选择 coordinator 地址，pytorchjob-port 取解析后的端口。Pod 通过 replica-type、replica-index 标签确定节点 rank，spec.nodeName 记录底层节点。硬 node affinity 限定经过验证的物理节点，强制 Pod anti-affinity 保证每节点一个 Pod。生产作业如果未得到已验证的设备 UUID 会终止。 [v1.9.0 PyTorchJob API](https://github.com/kubeflow/trainer/blob/v1.9.0/pkg/apis/kubeflow.org/v1/pytorch_types.go) · [v1.9.0 controller example](https://github.com/kubeflow/trainer/blob/v1.9.0/examples/pytorch/simple.yaml)

部署前核对 kubectl context、namespace、控制器部署可用副本数、CRD、PVC Bound、多机 RWX、节点 allocatable GPU/RDMA 扩展资源、服务端 dry-run。节点资源申请和限额一致。需要有相应资源读取及本 namespace 创建、读取、取消作业的权限。Rendezvous 用 Operator Master Service，配置 master_addr 可填写 operator 表示该来源。请求 Volcano 需确认 Operator 启动参数与 PodGroup CRD；若未启用，不设置 gang_scheduler。Pod 固定 digest，使用内存 emptyDir 提供 /dev/shm。如无公网许可，imagePullPolicy 为 Never，预先把镜像送到目标节点。无 privileged 或 hostNetwork 请求。 [Kubernetes GPU 调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Kubeflow v1 用户指南](https://www.kubeflow.org/docs/components/trainer/legacy-v1/user-guides/pytorch/)

generate 生成的 manifests 使用 preview 输出路径供审阅，真实运行从同一模板生成唯一名称和带授权的状态文件。不要直接 apply 预览文件。控制器设置 activeDeadlineSeconds、Never restart、失败限额 0，保留失败 Pod。协调端轮询 Failed/Succeeded 条件，将控制器状态写入文件；取消仅针对本次创建的唯一作业。正式运行必须能够访问 PVC 上的 Skill 代码、入口、项目、报告、数据和 checkpoint；安全上下文、卷 UID/GID 和调度能力以站点为准。

## SSH 与端口

SSH 使用已有配置、BatchMode=yes、StrictHostKeyChecking=yes 和有界连接超时。预先按现有站点流程建立 known_hosts、配置挂载和本地镜像缓存。所有节点先检查 run manifest 可读。远端 helper 核查实际 hostname 和挂载；协调端给每个节点分配唯一 node rank、收集 SSH 退出结果和日志。首次非零退出或超时触发对本次作业进程组的终止。取消前对照保存的 PID 和 Linux /proc 启动时间，Docker 依据本次随机作业专属容器名清理。若连接已丢失，查看 launcher_results.json 与远端 host-rank.json，使用该容器名或持有的进程凭据在站点侧完成清理。

非 K8s 的 rank 0 在所有节点可达且属于 master 的地址上选择端口。Slurm 已保留的端口优先，否则从 master_port 开始尝试 port_attempts 个候选（1–16，默认 1）。通过选定端口上的 bind 检测和按主机、用户、端口锁定的文件，避免同一套启动器互相争用，实际 endpoint 通过原子替换分发。在容器里需要跨作业协调时应将同一路径的 local_scratch 挂入容器。外部程序在检查和 torchrun bind 之间抢占端口仍会导致失败，保留日志并重新选择已授权端口。单次作业只有一个协调端选择端口。K8s 独立网络命名空间及服务分配避免节点级端口选择。rendezvous_timeout_seconds 控制 rendezvous；collective_timeout_seconds 由项目应用；IB verbs 重试和超时遵循已核验的设备与 NCCL 版本；walltime 或 test_timeout_seconds 控制作业总时长。

## 环境变量

| 变量 | 条件与默认 | 配置失误的影响 |
|---|---|---|
| NCCL_IB_HCA | 显式 IB/RoCE + 已知 HCA 时生成 =hca:port,hca:port | 前缀误匹配或漏掉 rail |
| NCCL_SOCKET_IFNAME | 使用配置的精确 IP 接口；rendezvous 地址独立配置 | bootstrap 超时或走错误网络 |
| NCCL_IB_DISABLE | 显式 TCP 设置 1，其余由运行栈探测 | RDMA 目标继承 1 将被拒绝 |
| NCCL_DEBUG | WARN；collective 或临时 debug_nccl 开启 INFO 和 INIT,NET | INFO 产生大量日志；按 pid、host 区分 |
| TORCH_NCCL_ASYNC_ERROR_HANDLING | 遵循所装 PyTorch 对应版本的默认行为 | 错误的异步终止策略可掩盖 rank 退出 |
| OMP_NUM_THREADS、MKL_NUM_THREADS | 默认实际 cpuset 除以本进程管理的 GPU 数，最少 1；可显式 omp_num_threads | 过量 CPU 线程拖慢通信 |
| UV_CACHE_DIR、HF_HOME | 仅在设置路径时导出，预分发缓存 | 大量 worker 同步拉取或访问慢速共享盘 |
| TORCH_EXTENSIONS_DIR、TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR | 以目标 digest、GPU arch、driver 和框架区分，再按节点和 local rank 隔离 | ABI 污染、锁竞争、额外编译 |
| CUDA_VISIBLE_DEVICES | 由调度器/运行时提供；生成脚本保留其映射 | 覆盖可能使用其他任务 GPU |

文档核验日期 2026-12-06。NCCL 环境变量参考 2.32.3 文档，设备精确匹配、诊断子系统及安装版本需在部署前逐项核对。对于旧栈，先查对应归档文档并在一机、两机上验证日志记录的实际传输和设备选择。未指定的 GID、算法和协议保留版本默认值。 [NVIDIA NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

每个 worker 读取实际链接的 NCCL 版本，并在创建进程组前与已指定的 nccl_version 交叉检查。对子系统过滤和分文件日志分别检查官方标注的引入版本。2.15.5 归档也明确给出了精确设备名及多端口语法。[NCCL 2.15.5 环境变量](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2155/user-guide/docs/env.html)

正式启动时每个 worker 对照目标验收记录核对 GPU UUID，每节点的 local rank 0 重新测量训练解释器、驱动、CUDA/NCCL、架构和受保护包身份，与 L5 的运行时摘要比较。重新分配或现场版本变化导致失败时，重新采样和验收。
