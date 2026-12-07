# 身份、实验记录和回滚

`python3 scripts/fingerprint.py --config "$R" --report-dir "$OUT" --node "$NODE"` 写入 environment_fingerprint.json。要采集实际解释器信息，在已分配的目标容器中用训练解释器执行同一命令并加 `--in-training-runtime`。控制面摘要中未知运行时字段为 null。实际 GPU 验证的 rank 会在运行时记录 torch、CUDA、架构及受保护分发包，生产绑定使用真实验收证据。顺序稳定的 canonical JSON（UTF-8、排序键、紧凑分隔）计算 SHA256。软件字段、硬件/网络字段和实验参数各自有摘要；时间、hostname、UUID、Job ID 和临时目录留在节点报告或运行记录里。

1. **Environment reproducibility** 要求恢复相同的平台、库来源、构建输入和有效 ABI，核对实际硬件与驱动。
2. **Experiment reproducibility** 还要恢复训练代码、本地修改、数据版本与排序、超参数、初始状态、并行布局及 checkpoint。
3. **Statistical reproducibility** 需要多个 seed、相同评估流程及分布/误差范围。
4. **Bitwise determinism** 涉及实际算法、归约顺序、驱动、编译器和随机数状态；固定前三项不能推出逐位相同。

协调进程生成 run_meta.json 与 config_snapshot.json，保留开始、结束和退出状态。异常启动保留已有证据。每个 rank 单独记录实际主机、设备、rank 和计算结果。git 状态分别读取 HEAD、暂存区、工作树和未忽略的相关未跟踪代码。dirty 运行尝试归档有限大小、按后缀允许的代码；含潜在凭据、超大源码或二进制资产时需提供人工审查的 source_snapshot_path，记录其摘要。工作目录/测试输出放在源码树之外。日志、训练参数、路径和项目 hook 均由运行者审阅；提供给项目代码的凭据仍遵循集群的秘密挂载策略。

对比时保留前后两个报告，运行 `python3 scripts/compare_env.py before.json after.json --format table`。实例字段可不同；架构、驱动、锁、编译器、torch、NCCL 等变化要评估 ABI 并重验。网络配置变更优先复验 L2/L3；项目参数或优化器变更优先复验 L4/L5。回滚从历史平台 manifest 或平台锁定的 index 恢复训练镜像、匹配锁、源码/数据和配置快照，核对目标节点，重新跑失效检查。保留新旧两份证据。

