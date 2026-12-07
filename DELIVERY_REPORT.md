# llm-training-env 交付与验收报告

**交付日期 2026-12-06。代码和控制面已在当前工作区测试。Native 示例的实际就绪状态为 UNCONFIGURED。** 真实训练镜像、目标分配和生产证据须在部署现场取得。交付未向集群提交作业，未安装到用户全局 Agent 目录。

## 交付与使用

本 Skill 服务于预训练、续训、SFT 和自定义模型、优化器或 CUDA kernel 实验。scripts/skillctl.py 将 inspect、generate、build、validate、diagnose 和 compare 接到同一目标配置上。主机、固定镜像、锁定的应用环境、实验数据与代码分别管理。训练授权与验收证据同时满足后，启动器才放行实际训练。

|目录|内容|
|---|---|
|SKILL.md、README.md、CHANGELOG.md|Agent 调用规则、安装测试步骤和版本说明|
|scripts/|Bash/jq 采样、Python 控制面、OCI/wheel 工具、运行时与验收程序|
|assets/|完整配置、五类 JSON Schema、镜像与 env 模板、真实空应用 uv.lock、四种 launcher 和四种框架 profile|
|references/|架构、兼容性、依赖、容器、调度、NCCL、验证、诊断、复现九篇专题|
|examples/|四套可渲染配置、操作手册及可执行的合成训练项目|
|tests/|静态检查、隔离的 CPU 失败注入、离线依赖测试及可选的真实 CUDA 编译测试|
|verification/|本次本地验收的机器可读摘要，独立于生产报告目录|

在目标 Git 仓库安装到 `.agents/skills/llm-training-env`（Codex）或 `.claude/skills/llm-training-env`（Claude Code）。[README.md](README.md) 给出避开同名覆盖的命令。可从对应客户端调用 `$llm-training-env inspect` 或 `/llm-training-env inspect`。独立运行示例：

```bash
python3 scripts/skillctl.py inspect
python3 scripts/skillctl.py generate --config examples/native-single-node/cluster.yaml --report-dir reports
python3 scripts/skillctl.py validate --config examples/native-single-node/cluster.yaml --report-dir reports --level L5 --dry-run
```

此示例预期退出码依次为 0、0、3。最后一个命令会列出 GPU 验证计划。报告目录供重跑使用；多机实际部署选择专用共享目录。

## 验收清单

勾选表示对应交付能力已经实现并有下列证据。**TESTED** 仅指证据列描述的测试范围，**IMPLEMENTED** 指已有可运行入口，**NOT_RUN** 标注未执行的现场验证，**BLOCKED** 给出外部阻塞。测试失败使用 **FAILED**。机器可读摘要保存了套件计数、实测工具链与设备可见性。[verification/local-acceptance.json](verification/local-acceptance.json)

|验收项|状态|证据与实际结果|
|---|---|---|
|[x] Agent Skills 格式|TESTED|tests/test_scripts.sh 与 preflight 的 L0.skill 解析 YAML frontmatter，校验名称、相对链接、长度和对应文件。入口含所要求的 18 个章节。|
|[x] Codex 和 Claude Code 调用|TESTED 路径；客户端会话 NOT_RUN|在临时 Git 仓库按两种官方项目目录创建引用，从两条路径执行 skillctl.py inspect --dry-run 均返回 0。当前托管环境禁止启动嵌套客户端，codex/claude 直接运行均返回 78，无法验收客户端 UI 内的触发。|
|[x] 六种模式|TESTED 控制面|四套配置经 skillctl generate；真实 inspect 采样、L0、L5 dry-run、build 草稿拒绝、compare 表格与 diagnose 文件读取均实际运行。|
|[x] 配置与 Schema|TESTED|assets/cluster.yaml、assets/schemas/cluster.schema.json；tests/test_config.py 验证逐字段来源、冲突、重复键、argv 类型、占位符和未知关键值。|
|[x] 环境探测|TESTED 当前主机|scripts/discover_env.sh 在 n01 生成可解析报告。实际采样可用 CPU 为 192，9 个 sysfs RDMA 端口，当前进程可读写 verbs 设备为 0；GPU 计数未知，实际 CUDA 可见设备为 0。|
|[x] 固定基础镜像 digest|TESTED 离线逻辑；现场构建 NOT_RUN|scripts/image_pipeline.py 在构建前核对配置、兼容性记录、真实基础 OCI/registry 身份和平台。tests/test_image.py 验证缺 digest、不同平台、内容与归档校验。|
|[x] 固化最终训练镜像|TESTED 归档校验；真实目标 digest NOT_RUN|同一测试对真实测试字节计算 digest 并复核 manifest/config/blob；构建入口核验最终导出的 OCI 并记录 BUILT、源与最终身份，启动器按 digest 引用。|
|[x] 重依赖预编译和锁|TESTED 真实编译|tests/test_cuda_wheel.py 经 scripts/build_wheel.py 调用 nvcc 编译本地 .cu，构建 wheel，复核源码和 wheel SHA256，cuobjdump 核实内含 sm_80。目标项目各算子执行 NOT_RUN。|
|[x] uv 与 ABI 保护|TESTED CPU 安装链|assets/uv.lock 由实际 uv 求解；uv lock --check --offline 通过；tests/test_image.py 显式离线解析并将测试 wheel 安装进临时环境，比较受保护包并拒绝版本/来源冲突。目标 NGC 环境重验 NOT_RUN。|
|[x] 全节点一致性|TESTED 模拟|scripts/check_cluster.py 和 tests/test_failures.py 覆盖缺报、重复/变化的分配、驱动、卡数、附加 runtime 数据；允许不同 GPU UUID。|
|[x] GPU、网络和存储拓扑|TESTED 本机采样与模拟|tests/test_failures.py 检查 CPU/cgroup 容量、最小显存、rails、link layer、端口、权限、ECC、TCP 无 verbs、DMA-BUF 无 peermem。目标集群物理路径 NOT_RUN。|
|[x] NCCL 配置与通信|TESTED 计划与证据解析；GPU 通信 NOT_RUN|scripts/nccl_bench.py 构造三个官方 benchmark 的有界命令；scripts/smoke_train.py 实现三种 collective 的数值/延迟/busbw 测量。tests/test_preflight.py 拒绝 transport 错误、rank 缺失、异常指标。|
|[x] 四类启动器|TESTED 渲染与监督；集群执行 NOT_RUN|tests/test_launch_workflow.py 走公开入口生成四种计划，测试 SSH 断线、K8s deadline 取消和真实 CPU 子进程 SIGINT。|
|[x] 进程布局|TESTED 命令与进程归属|tests/test_render.py 的两类 Slurm 布局验证每节点一个 torchrun 或每 GPU 一 task 直接启动，核对 tasks、ranks、进程退出传播。|
|[x] 统一 rendezvous|TESTED 模拟；真实 socket bind BLOCKED|tests/test_render.py 注入端口冲突，核查协调者决策与失败退出。沙箱拒绝创建 IP socket，真实 bind/retry 用例自动跳过。|
|[x] L0–L5 preflight|TESTED L0、计划与门禁回归；L1–L5 GPU NOT_RUN|tests/test_gate_roundtrip.py 在临时目录序列化测试专用证据、复验并检测篡改；tests/test_preflight.py 验证范围、失效、必需 NOT_RUN 和真实运行收据要求。|
|[x] 最小训练、checkpoint 与恢复|IMPLEMENTED；目标训练 NOT_RUN|scripts/smoke_train.py、scripts/framework_probe.py、examples/experiment.py 包含真实计算、梯度同步、优化器、save/load 及恢复后更新。tests/test_preflight.py 对失败/缺失恢复证据阻断启动。|
|[x] Environment Fingerprint|TESTED|scripts/fingerprint.py；tests/test_fingerprint.py 证明键序、hostname 不影响核心哈希，锁变化导致环境摘要改变，实验参数只改变实验摘要。|
|[x] Run Metadata|TESTED|tests/test_fingerprint.py 创建真实 Git 仓库，区分 staged/unstaged/untracked，验证源码快照、原子 JSON 和 Schema。tests/test_launch_workflow.py 核验取消状态和退出码。|
|[x] 差异比较与复验|TESTED|scripts/compare_env.py 支持 JSON/表格，测试区分实例字段和 ABI 漂移并屏蔽 argv 中的凭据。references/reproducibility.md 说明按历史 digest、锁及快照回滚。|
|[x] 故障诊断|TESTED 日志分析|scripts/diagnose.py 含 14 类证据匹配；tests/test_failures.py 运行日志分类、核对证据行号及脱敏。产出推断、替代解释、验证、修复、副作用、复验。|
|[x] 权限控制|TESTED 否定路径|tests/test_render.py、tests/test_launch_workflow.py、tests/test_preflight.py 验证资源上限、未授权生产拒绝、作用域与凭据；不自动提权。推送、GPU 作业和正式训练各自保留授权边界。|
|[x] 四套端到端示例|TESTED 配置与计划；实际作业 NOT_RUN|examples 下 Megatron/Slurm、DeepSpeed/K8s、FSDP/SSH、Native/local 均通过解析和实际渲染。每套含操作命令、预期状态、配置和共享的实际训练入口。|
|[x] 静态测试|TESTED|tests/test_scripts.sh 实际执行 Bash/Python 语法、JSON/YAML、Schema、Skill 引用、Dockerfile 静态规则、渲染、帮助、dry-run。ShellCheck 与 Hadolint 在本机未安装，NOT_RUN。|
|[x] 模拟失败测试|TESTED|配置、硬件、依赖、调度器、证据、回滚、checkpoint 和取消用例由 tests/test_*.py 执行；见下方覆盖说明。|
|[x] 未执行真实项目显式标记|TESTED|Native 草稿 L5 dry-run 实际得到 UNCONFIGURED、退出 3，L1.cuda/L4.smoke/L5.target 为 NOT_RUN。双机与多卡验收同样没有真实证据。|
|[x] digest、哈希和测量来源|TESTED|四个示例的实际镜像 digest 为 null；uv.lock 来自求解，wheel/OCI 测试摘要来自测试产物字节。报告未给出生产镜像身份、通信带宽或训练测量值。|

## 测试复现与边界

```bash
bash tests/test_scripts.sh
# 有匹配 nvcc、cuobjdump、PyTorch 和 pip 的既有 builder 时，连同真实编译测试运行
LLM_WHEEL_TEST_PYTHON="$TRAINING_BUILDER_PYTHON" bash tests/test_scripts.sh
```

本次完整运行退出码为 **0**。共 **60 项，59 项通过，1 项跳过**；唯一跳过项为沙箱限制下的真实 IP socket 绑定。静态阶段另有两个缺工具的 NOT_RUN 项。

本次 CUDA builder 的解释器能导入 torch 2.11.0+cu130，nvcc 为 12.8，GCC 为 11.4.0。为现有 builder 的 pip 模块使用系统提供的 pip wheel 作为临时 PYTHONPATH。测试自定义 fatbin 仅依赖 nvcc，不能据此确认上述 CUDA/PyTorch 组合的训练兼容性。控制面实测 Python 3.10.12、PyYAML 5.4.1、jsonschema 3.2.0、uv 0.12.13。可按 README 在另一个隔离环境中安装所列固定控制面依赖。

失败注入覆盖驱动/卡数不一致、不支持的 CUDA 组合、缺 digest/lock、uv 遮蔽风险、IB/RoCE/TCP 冲突、缺 RDMA 设备、可用 DMA-BUF 且无 peermem、挂载权限错误、缺节点、Master Port 冲突、world size 错误、缺 Pyxis/CRD、通信错误/回退、恢复失败、取消和环境指纹变化。分布式存储检查采用各节点 leader 环读 nonce，CPU 测试覆盖节点增多时的文件操作规模。JIT 测试覆盖一次预热、每 rank 独立缓存、未授权编译和预热后缓存变化。

|真实运行项目|本次结果|部署现场的验证入口|
|---|---|---|
|Docker 构建及最终 digest|NOT_RUN · Docker daemon socket 权限不足，缺真实基础材料与构建授权|填齐构建缺项后用 skillctl.py build --dry-run，按 references/container-build.md 授权构建并核验归档|
|CUDA 初始化|当前控制机探测 **FAILED**：nvidia-smi 返回 9，torch.cuda.init() 抛出 No CUDA GPUs are available；目标镜像 L1 **NOT_RUN**|validate --level L1 --authorize-gpu|
|CUDA kernel 与目标精度|NOT_RUN · 无可使用的训练 GPU 和已构建目标镜像|同一 L1，提供 heavy-deps.lock 和项目 kernel_probes|
|本机/跨机 NCCL、共享存储、目标规模|NOT_RUN · 无对应分配，9 个可见 sysfs 端口未提供当前会话 verbs 访问权|在各节点采集报告，check_cluster.py 汇总，再按预算执行 L2、L3 和 L5|
|框架训练、保存和恢复|NOT_RUN · 缺目标 GPU、镜像及挂载|validate --level L4 --authorize-gpu；真实项目 target_probe 和目标规模需经 L5|

## 部署前仍需确定

以原样 Native 配置本次生成的 required_inputs.json 为例，生产输入仍缺 base_image、base_image_digest、container_cuda_version、driver_version、framework_version、git_commit、gpu_architecture、gpu_type、python_version、training_image_digest、uv_version。构建还需可信 uv_wheel_sha256。示例指向的 /shared/env 下项目 uv.lock、重依赖锁、wheelhouse 与 compatibility.json 均须部署。其他三个场景还需核对实际节点、网卡/rails、Operator 或 Slurm 插件、容器转换身份、共享卷、并行布局和资源额度。

本次采用固定基础解释器、导出冻结的应用依赖、离线哈希安装和安装前后保护比对。已有镜像要复用，应具备同等验证材料和 /opt/llm 运行时布局，必要时派生薄层。Kubernetes 主实现选择 Training Operator v1.9 的 PyTorchJob；SSH 和调度器需要真实共享的控制文件路径。MPI 官方测试依赖同一镜像中的 MPI 版 nccl-tests；插件日志格式不受支持时需要按对应版本适配取证。带宽验收取决于相同规模/拓扑的健康基线。JIT 约束覆盖常见编译器和缓存，第三方库内部的纯内存编译仍需项目探针取证。现场控制文件和原始证据应由可信协调者持有；本地哈希能发现变化，不能认证证据文件的发布者。

正式验收的完整命令、所需授权与逐级预期见 [references/validation-protocol.md](references/validation-protocol.md)。所有实际训练和推送操作仍取决于目标和本次明确授权。

