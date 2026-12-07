# 分级验收与证据

协调进程在独占报告目录中运行。选择共享、持久、被 Git 忽略的目录，所有计算节点需要在相同路径看到 Skill、项目、probe 输出和 checkpoint。将目标 YAML 解析为 resolved_config.json。先执行下列计划，检查输出中的每项命令、总卡数、节点、超时和写入位置，再取得对应授权。

```bash
python3 scripts/preflight.py --config "$R/resolved_config.json" --report-dir "$R" --level L3 --dry-run
python3 scripts/preflight.py --config "$R/resolved_config.json" --report-dir "$R" --level L3 --authorize-gpu
```

|范围|实际操作|通过条件|
|---|---|---|
|L0|解析 frontmatter、引用、Bash/Python、schemas、YAML、Dockerfile；在临时目录渲染；检查真实 locks、入口和 Git commit|模板测试可在 CPU 上通过。草稿缺少关键输入会记录 NOT_RUN|
|L1|指定训练解释器中实际 CUDA 运算、精度、ABI 快照、依赖完整性、镜像 lock、已声明重依赖 kernel|所有断言成功，rank 记录实际设备 UUID、编译与运行时版本|
|L2|单机不同 GPU、P2P 能力矩阵、NCCL 三种 collective、多种消息长度、结果校验|核对实际 ranks 和映射；P2P 能力按硬件拓扑解释|
|L3|两节点 rendezvous、channel 日志、共享 checkpoint 路径上有界 nonce 读写、rank 性能|每 rank 的数据通道和期望后端一致，各节点 leader 写入一次并环读另一节点的 nonce，所有 rank 用 all-reduce 接收失败状态|
|L4|代表性小组运行两次梯度累积、同步、step、save/load、恢复后与连续训练对照及所选框架实际 exercise|所有 worker 完成，保留 checkpoint 和 run_meta.json；自定义组件按项目 probe 验收|
|L5|明确授权的完整分配，针对目标集群一致性、实际世界大小、全体 rank 带宽与项目训练/恢复|目标框架、优化器和实际配置的短程训练通过；每个参与者保留证据|

执行是累积的。目标只有一个 GPU 时，相应的多卡或双机阶段不适用。max_test_gpus 对整个作业计数。级别和限额共同约束执行，资源不够的必需检查记 NOT_RUN。小规模 Megatron 组需能容纳 TP×PP×CP；代表性参数不同于目标时另建配置、另存报告。L3 和多机 L4/L5 需要共享 checkpoint 路径。每个测试只在新建随机子目录内写入，成功和失败目录都保留给所有者。

**先获取所有节点报告。** 在每个分配节点运行以下采集命令，把输出放到共享 R 下的 nodes 目录。R、技能路径和项目路径由操作者选定。

```bash
mkdir -p "$R/nodes"
scripts/discover_env.sh --config "$R/resolved_config.json" > "$R/nodes/$(hostname).json"
# 协调节点上
python3 scripts/check_cluster.py --config "$R/resolved_config.json" --reports "$R"/nodes/*.json --report-dir "$R"
python3 scripts/preflight.py --config "$R/resolved_config.json" --report-dir "$R" --level L5 --dry-run
# 审阅目标规模和预算并明确授权后
python3 scripts/preflight.py --config "$R/resolved_config.json" --report-dir "$R" --level L5 --authorize-gpu
```

**项目级验收约定。** 把 kernel_probes 配置为包名到仓库内 Python 文件相对路径的映射。为已内建算子保留空映射即可，重依赖锁的 required_ops 将由镜像验证器实际运行。对自定义模型、kernel、优化器和 Megatron schedule 提供 framework_probe；L5 总是要求 target_probe。每个文件实现 `validate(context) -> True`。进程已建立 NCCL group 并选择自己的 GPU，context 包含 config、rank、local_rank、world_size、device；训练 probe 另有本次专属 checkpoint_dir。用项目自己的训练配置构建模型、并行组和 optimizer，至少断言非零更新、有限梯度、目标 checkpoint save/load 及再训练一步。所有 ranks 调用同序集体操作；异常直接向上传播。执行前审阅代码和命令行，测试脚本享有训练进程的权限，授权适用于被审阅的 Git 状态。

内建 native 使用 DDP 和 AdamW；FSDP1/2 使用对应 wrapper 及 Distributed Checkpoint；DeepSpeed 使用配置的 parallelism_config.zero_stage，在每个 rank 保存，再创建新的 engine 并恢复 optimizer；Megatron-Core 检查模型并行分组和实际 TP 张量运算，项目 probe 承担模型 schedule/优化器及专用 checkpoint。L5 的 target_probe 使用完整训练参数验证工程实际入口逻辑。控制器捕获探测文件哈希和 Git 变更。若项目用不同版本 API，请按镜像中锁定版本适配并重新验收。[PyTorch 2.9 DCP](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html) · [FSDP2](https://docs.pytorch.org/docs/2.9/distributed.fsdp.fully_shard.html) · [DeepSpeed 0.20.3 checkpoint API](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)

**就绪门禁。** 可复用的生产许可只由完整目标验收产生，包括单节点目标。要求 L5、有效目标、必需 PASS、实时节点报告、匹配的环境/代码/锁、实测 rank 明细和未过期的 validation_max_age_seconds。训练仍需单独授权。verify_ready 在 launch 前复查证据文件、网络日志、指纹、Git 和时间。报告目录属于信任边界；把验收产物置于受访问控制的存储，只有协调者可发布就绪报告。生成与构建阶段的状态分别是 CONFIGURED/BUILT。缺失输入为 UNCONFIGURED，必需失败为 BLOCKED。低成本已完成的运行是 PARTIALLY_VALIDATED。可选性能 WARN 的风险范围随报告保存；性能是必需条件时，设置可比较的基线并在 required_checks 中声明相应性能检查。退出码 0 表示请求范围通过，1 表示必需失败，2 表示参数无效，3 表示必需证据不足。

在 L5.target 中，每个目标 GPU 重新执行选定精度运算与全部 required_ops 或项目 kernel_probes；每节点 local rank 0 在共享屏障前核验镜像中受保护基础包的完整内容。每个 rank 检查运行时 driver、实际内存中加载的 CUDA runtime、compute capability、PyTorch、NCCL 和框架版本。DeepSpeed 与 FSDP 的恢复测试会在新实例加载 checkpoint 后执行一次更新，并与从原实例连续训练的输出对比。

生产 gate 重新解析原 cluster.yaml，核对 launch_state、成功 run_meta、目标级实测 rank/锁/框架 probe、配置快照与完整报告摘要。未受信的历史日志、独立生成的 rank JSON 或裸 PASS 字符串无法作为完整证据。直接运行 preflight.py 的 dry-run 在所选目录写 preflight-plan.json；正式运行持有同目录互斥锁，获授权的新验收会先使旧许可失效。请区分源文件真实变更与报告目录写入引起的 Git dirty 差异。
