# Megatron-Core + Slurm

2 台 H100，各 8 卡，IB，Pyxis/Enroot。TP=2、PP=2、DP=4，16 = 2×2×4。L4 至少需要能放下一个四卡模型并行组。示例代码用 Megatron-Core 的 TP/PP/DP 组训练两阶段分片线性层，反传梯度、同步副本、分别保存和恢复模型与 AdamW 状态。 这是可渲染的部署草稿。硬件数量、节点名和路径仅用于演示；未给出可用于生产的版本组合或镜像 digest。命令均从 Skill 根目录执行。

把真实 scontrol hostnames 写入 node_list，在已有 allocation 内运行一次 srun 每节点一 task；检查 srun --help 支持 Pyxis，再将经过校验的 squashfs 及 OCI 来源记录到 runtime_image_*。目标例子固定 H100 名称和架构仍需由 nvidia-smi 确认。

## 按目标配置运行

```bash
CFG=examples/megatron-slurm/cluster.yaml
OUT="$(mktemp -d)"  # 本地预览。实际集群改为已分配且每个节点可见的专用目录
R="$OUT/resolved_config.json"
python3 scripts/skillctl.py inspect --config "$CFG" --report-dir "$OUT"
python3 scripts/skillctl.py generate --config "$CFG" --report-dir "$OUT"
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L0
```

预期产生 discovered_env.json、required_inputs.json、resolved_config.json、环境脚本、启动模板和 preflight.json。原样示例的关键输入为 null，L0 为 UNCONFIGURED/退出 3。按 references/compatibility.md 和 references/dependency-management.md 用真实材料补齐并重新 generate。将示例放在版本受控项目中，保持 project_root 指向含 examples/experiment.py 和 scripts 的目录。配置已选定示例项目自己的训练入口和 target_probe；迁往真实模型时换成该模型的最短训练与恢复测试。仅在资源和构建都已授权时运行下面的对应阶段。

```bash
python3 scripts/skillctl.py build --config "$CFG" --report-dir "$OUT" --dry-run
# 若需首构，授权后使用；离线 builder 须已预置 base
python3 scripts/skillctl.py build --config "$CFG" --report-dir "$OUT" --authorize-build --offline-builder
# 用构建报告中的真实训练镜像 digest 更新目标、分发产物并重新 generate
python3 scripts/skillctl.py generate --config "$CFG" --report-dir "$OUT"
```

在每个实际目标节点的相同可见性与挂载中执行一次采样；下列命令中的 glob 仅匹配本次采集的文件。核对表格中每个必需项及分配覆盖度。

```bash
mkdir -p "$OUT/nodes"
bash scripts/discover_env.sh --config "$R" > "$OUT/nodes/$(hostname).json"
python3 scripts/check_cluster.py --config "$R" --reports "$OUT"/nodes/*.json --report-dir "$OUT"
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L1 --dry-run
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L1 --authorize-gpu
```

先在 cluster.yaml 显式设置本次允许的节点数与**总 GPU 数**，需要调度器提交时开启 allow_job_submission，重新 generate 和汇总。单机多卡通信用 L2，双机通信和持久化读写用 L3，最小训练与恢复用 L4。在没有相应证据时必需检查为 NOT_RUN/FAIL；许可和规模不会从样例推导。

```bash
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L4 --authorize-gpu
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L5 --dry-run
# 仅在批准目标规模后
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L5 --authorize-gpu
"$OUT/launchers/slurm.sh" --dry-run
# 仅在已有就绪证据且用户另行批准正式运行时
"$OUT/launchers/slurm.sh" --authorize-training
```

验收输出应包含实际 rank 证据、与 transport/带宽有关的判断（跨机时）、checkpoint 恢复、环境指纹及该 run 的 run_meta.json。生产 gate 会在环境、源码、有效期、节点分配或锁发生关键变化后要求复验。


重依赖锁为本例 megatron-core 声明 required_ops 为单项 tp-reduce-matmul。examples/megatron-slurm/kernel.py 在单卡及实际 TP 组中调用训练使用的 Megatron 归约、CUDA 矩阵乘和反传，并核对数值及梯度。新增 fused attention、Transformer Engine 或自定义扩展时，分别提供覆盖对应实际算子的锁和探针。Megatron 版本固定到项目使用的真实发布/commit，按其官方 API 核验探针。 [Megatron-Core 官方源码](https://github.com/NVIDIA/Megatron-LM)
