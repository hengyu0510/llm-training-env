# LLM Training Environment Engineering & Validation

从训练项目的目标配置出发，采集宿主机证据、固化依赖与镜像，逐步验证到多机训练和恢复。操作规约在 [SKILL.md](SKILL.md)，本次交付验收在 [DELIVERY_REPORT.md](DELIVERY_REPORT.md)。

## 项目级安装

将本目录置于目标 Git 仓库内。在目标仓库根运行下面**对应的一行**；示例假定源码位于该仓库的 `llm-training-env/`。命令检查同名文件和符号链接，遇冲突即停止。跨机器分发时保持完整目录和执行位。也可将整个目录复制到该位置；先检查目标不存在。生成的绝对运行路径须在分发后的环境重新渲染。

```bash
( set -eu; src="$(realpath llm-training-env)"; dest=.agents/skills/llm-training-env; test ! -e "$dest" && test ! -L "$dest" || exit 2; mkdir -p .agents/skills; ln -sT -- "$src" "$dest" )
( set -eu; src="$(realpath llm-training-env)"; dest=.claude/skills/llm-training-env; test ! -e "$dest" && test ! -L "$dest" || exit 2; mkdir -p .claude/skills; ln -sT -- "$src" "$dest" )
```

从该仓库打开会话。Codex 输入 `$llm-training-env inspect 当前项目，仅做只读探测`，Claude Code 输入 `/llm-training-env inspect 当前项目，仅做只读探测`。核对 Agent 实际显示的 Skill 与执行的工作路径，然后要求其执行 `generate --dry-run`。终端、沙箱、远程会话和托管平台的工具授权可能不同。项目与用户级位置依当前官方文档核验于 2026-12-06。个人安装位置分别为 `~/.agents/skills/` 和 `~/.claude/skills/`，本交付只写工作区。 [Codex Skills](https://developers.openai.com/codex/skills/) · [Claude Code Skills](https://code.claude.com/docs/en/skills) · [Agent Skills Specification](https://agentskills.io/specification)

## 快速运行

在 Skill 根目录操作。宿主机采样仅用 Bash、jq、GNU timeout 和系统命令。控制面使用 Python 3.10+、PyYAML 和 jsonschema。若缺依赖，在项目本地虚拟环境中、获准访问包源后执行以下安装；离线时增加 `--no-index --find-links /已验证的控制面wheel目录`。训练镜像使用自己的固定解释器。

```bash
python3 -m venv .control
.control/bin/python -m pip install 'PyYAML==6.0.2' 'jsonschema==4.23.0'
source .control/bin/activate
```

```bash
python3 scripts/skillctl.py --help
python3 scripts/skillctl.py inspect
OUT="$(mktemp -d)"
CFG=examples/native-single-node/cluster.yaml
python3 scripts/skillctl.py generate --config "$CFG" --report-dir "$OUT"
python3 scripts/skillctl.py validate --config "$CFG" --report-dir "$OUT" --level L0
bash tests/test_scripts.sh
```

原样示例的 L0 预期返回 3，`preflight.json` 中缺项为 NOT_RUN。它可以检查渲染和静态规则。正式部署需替换样例值、完成兼容性核验并提供真实 digest 与锁。输出目录应在项目以外或受 Git ignore 管理，生产时使用所有节点可见的持久化路径。建议按目标和验收活动分别建目录，避免并发覆盖。

|命令退出码|意义|
|---|---|
|0|命令成功，草稿生成、计划或读取本身可以成功|
|1|必需检查失败或执行失败，查看检查 JSON、stderr 和作业记录|
|2|输入无效、启动门禁拒绝或调用方式错误|
|3|必需检查缺少证据、未运行或风险未解决|
|124|启动器达到运行时限，记录为失败|
|130 / 143|用户中断或终止；由启动器记录子进程状态|

基础采样返回 0 意味成功记录当时可见的证据，字段允许为空。检查工具把 JSON 写 stdout、表格写 stderr。实际启动器在 run 目录保存 stdout、stderr、rank 日志及元数据。诊断和比较是分析命令，差异分类及推断在 JSON 中。

## 示例

- [Megatron-Core、Slurm 和 Pyxis](examples/megatron-slurm/README.md)
- [DeepSpeed ZeRO 和 Kubernetes](examples/deepspeed-k8s/README.md)
- [FSDP、SSH 和共享存储](examples/fsdp-ssh/README.md)
- [Native PyTorch 单机](examples/native-single-node/README.md)

