# DeepSpeed ZeRO + Kubernetes

2 台 A100，各 4 卡为示例分配，RoCE、ZeRO stage 2、Kubeflow Training Operator v1.9 系列 PyTorchJob。重新创建 engine 再载入 ZeRO checkpoint。 这是可渲染的部署草稿。硬件数量、节点名和路径仅用于演示；未给出可用于生产的版本组合或镜像 digest。命令均从 Skill 根目录执行。

在 PVC 中分发 Skill、代码、锁与报告，设置实际 namespace、PVC 和节点插件公布的 rdma_resource_name，确认可用的 Operator deployment。为使用的 DeepSpeed op 配置 DS_BUILD_OPS 或具体开关并提供实际算子测试。以 Rdma link layer Ethernet 和 rank NET 通路证据共同确认 RoCE。

## 按目标配置运行

```bash
CFG=examples/deepspeed-k8s/cluster.yaml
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
python3 scripts/launch.py --config "$R" --report-dir "$OUT" --dry-run
# 仅在已有就绪证据且用户另行批准正式运行时
python3 scripts/launch.py --config "$R" --report-dir "$OUT" --authorize-training
```

验收输出应包含实际 rank 证据、与 transport/带宽有关的判断（跨机时）、checkpoint 恢复、环境指纹及该 run 的 run_meta.json。生产 gate 会在环境、源码、有效期、节点分配或锁发生关键变化后要求复验。


## 在受控 builder 预编译示例 op

以下变量指向已核验来源的实际值：TRAIN_PY 是目标基础镜像内解释器，DS_SDIST 是版本固定的本地源码包，DS_URL、DS_SHA256 和 DS_VERSION 来自审核过的发布清单，GPU_CC 为实际 compute capability。审阅输出计划后添加构建授权。锁中应产生真实 wheel_filename、wheel_sha256、build_flags 和 required_ops；L1 和 L5 在 CUDA 上实际执行 fused Adam 参数更新。

```bash
"$TRAIN_PY" scripts/build_wheel.py --name deepspeed --version "$DS_VERSION" \
  --source "$DS_SDIST" --source-url "$DS_URL" --source-sha256 "$DS_SHA256" \
  --arch "$GPU_CC" --flag DS_BUILD_FUSED_ADAM=1 --required-op deepspeed-fused-adam \
  --wheelhouse "$WHEELS" --lock "$HEAVY_LOCK" --authorize-build
```
