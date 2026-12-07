# 依赖分层、构建与缓存

核验日期 2026-12-06。本实现选择单一受控的 base Python 环境。镜像构建在原解释器中安装应用层，固定入口 /opt/llm/bin/python 转发到该解释器。控制面 python3 只处理 YAML、schema 和报告。训练节点直接运行固定解释器，无需 uv 解析或启动时安装。assets/pyproject.toml 是空应用配置，assets/uv.lock 由本机 uv 0.12.13 真实离线解析。该 bootstrap lock 只适用于空应用。以实际项目的版本和架构重新生成 lock。[uv 锁定与同步](https://docs.astral.sh/uv/concepts/projects/sync/)

## 准备应用层

* 在固定 base 内列出 torch、triton、numpy、团队指定二进制包，记录精确版本（包括本地版本后缀）与来源。运行 `python3 scripts/check_dependencies.py snapshot --packages torch triton numpy --snapshot protected.json --constraints constraints.txt` 得到版本、解释器、安装位置、关键文件和源信息哈希。将实际存在且必要的包名录入 protected_deps，并将精确 version pins 放入 pyproject 的 `[tool.uv].constraint-dependencies` 数组。assets/constraints.txt 可保存审阅副本。私有 NGC 构建若在公共索引没有相应元数据，应在离线索引提供匹配版本的真实 wheel，或重新选择兼容的 base。遇到冲突让构建失败。
* 将 `cluster.yaml.python_deps` 同步到相邻 `pyproject.toml` 的 `project.dependencies`。将 uv_lock_path 指向同目录 uv.lock。联网解析须获授权；已有完整镜像库时可运行 `uv lock --offline --python "$BASE_PYTHON"`。先为求解器准备和 target 相同的包元数据与受控 index 配置，再预取所有目标 marker 对应的 wheel。wheelhouse 可从联网构建区只读分发；编译型应用依赖也需先形成可校验 wheel。缺目标平台 wheel 时停止。
* 构建阶段先 `uv lock --check --offline`，再 `uv export --frozen --no-dev --no-emit-project --no-emit-package NAME`，逐一排除已经核验的底层包，保留其传递依赖。对保护包逐项检查 universal lock 中的候选版本与已安装版本。多平台锁内候选版本不一致时拆分按平台的 lock。保护包可以出现在 lock 中；其运行时来源由 base digest 或经过核验的重依赖 wheel 确定。
* 用 `uv pip install --python ... --require-hashes --no-deps --reinstall --only-binary :all: --no-index --find-links ...` 安装导出清单。--reinstall 确保已有同名同版本的应用包也来自锁定产物。以此避免精确同步删除 NGC 未列入项目的包、独立 virtualenv 遮蔽 base 包、或 --inexact 仍替换传递依赖。构建比对受保护文件实际内容、路径、import 路径、源与版本，再做 pip check。遇到基础镜像已有破损依赖时选择修正上游 base；不要用版本 override。L1 在真实 GPU 上运行包含前反向/优化器更新的 kernel probe。[uv 命令参考](https://docs.astral.sh/uv/reference/cli/)

## ABI 敏感的组件

按是否调用 C++/CUDA、是否依赖 PyTorch ABI、目标 kernel、首次运行编译和更新成本归层。官方 wheel 的平台标签仅说明 Python/OS ABI；检查目标 SM、CUDA、PyTorch、本地库和项目实际算子。已内置于 NGC 的组件可加入 protected_deps，再用 kernel_probes 测其实际路径。自编译组件列入 heavy_deps，使用同一 target base 的短命离线 builder 构建一次。Python、编译工具、nvcc、构建后端以及子模块需已由 base digest 固定或从固定来源预置。审核并打包包含全部子模块的实际源码快照，独立核验其 archive SHA256，保存可信原始 URL 和 commit。没有重依赖时可将 assets/heavy-deps.lock.template 复制为实际空清单；有重依赖时空清单会被拒绝。

以下展示 DeepSpeed fused Adam 的构建形状。变量必须来自已确认的项目输入。先执行计划，再在外部已隔离网络、CPU/内存上限明确的构建容器内追加 `--authorize-build`。pip 的 --no-index 约束 pip，任意源码构建后端自身仍需外部出网隔离。

```bash
python3 scripts/build_wheel.py --name deepspeed --version "$DS_VERSION" \
  --source "$DS_SDIST" --source-url "$DS_SOURCE_URL" --source-sha256 "$DS_SHA256" \
  --arch "$COMPUTE_CAPABILITY" --flag DS_BUILD_FUSED_ADAM=1 --flag MAX_JOBS=4 \
  --required-op deepspeed-fused-adam --wheelhouse "$WHEELS" --lock "$HEAVY_LOCK"
```

针对每个目标 compute capability 重复传 `--arch`。工具设置 TORCH_CUDA_ARCH_LIST，项目特定 arch flags 参照选定包发布版的构建脚本。DeepSpeed 需按目标选择 DS_BUILD_OPS 或具体 DS_BUILD_*；在无 GPU builder 预编译后仍须验证所需 op 的真实执行。[DeepSpeed 预编译](https://www.deepspeed.ai/tutorials/advanced-install/)

FlashAttention 检查对应分支、head dimension、dtype 和 SM，必要时显式强制源码构建。Transformer Engine 可能包含多个分发包并要求指定框架和 arch；Apex 按目标开启 CPP/CUDA extensions。Megatron-Core 与自定义包若需官方专用编译入口或特定 flag，先审阅并扩展 scripts/build_wheel.py 的 flag 允许清单，保留 provenance。L1 内置 flash-attn、deepspeed-fused-adam、apex-fused-adam、transformer-engine-linear 算子。其他 kernel 用经审核的项目级 kernel_probes 运行其真实数据路径；记录输入形状、dtype 和 GPU。未知适配器会阻止验收。[FlashAttention](https://github.com/Dao-AILab/flash-attention) · [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) · [Apex](https://github.com/NVIDIA/apex) · [Megatron-Core 安装](https://docs.nvidia.com/megatron/install)

## JIT 与大规模分发

* 预编译扩展进入按 base digest、Python ABI、torch、编译器、SM 划分的 wheelhouse。原子更新 lock，文件名冲突的 wheel 需使用新目录。将镜像和只读数据/模型缓存先分批预分发，训练任务运行时只读。
* Triton、Inductor/torch.compile 和输入形状相关 kernel 可能要求目标 GPU 编译。仅在 allow_runtime_jit 开启、列明算子和 shape/dtype 范围后预热。由每节点一个进程持节点本地锁启动有界预热；相同 GPU/驱动/ABI 和 shape 的 ranks 在 barrier 后复用其产物。不支持安全共享写的缓存按 rank 使用私有副本。记录首次与再次执行冷/热时间、编译日志和缓存文件变化。持续出现编译须审阅原因。
* 将 TORCH_EXTENSIONS_DIR、TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR 放在节点本地 scratch 的环境指纹命名空间。uv 高频临时缓存与 HF 下载临时文件也放本地。跨节点共享缓存使用只读预发布、锁和原子 rename。Python 环境随镜像分发；checkpoint/最终日志使用持久卷。单独授权缓存回收或目录删除。

scripts/jit_policy.py 在每个实际 worker 进入项目代码前应用策略。默认 allow_runtime_jit=false 时显式锁住三个编译缓存的创建，并在 Python subprocess 审计事件上拒绝已知编译器的直接启动。通过底层 C 库、GPU 驱动内部或其他未纳管后端进行的内存编译需结合该后端日志进行项目级检查。开启时同时配置 torch_extensions_dir、triton_cache_dir、jit_cache_dir 和项目内 jit_warmup_probe。该 Python 文件须定义 `warmup(context)`，使用 context["device"] 及 context["config"] 中的 shape、precision、并行配置运行获准的算子，断言正确后返回 True。该单卡入口在独立进程运行且不初始化分布式通信。按训练镜像、GPU、驱动、项目 commit、形状参数、精度、预热代码和 hostname 划分缓存。一个节点只由持 flock 的 worker 完成首次成功预热，其他 rank 从同一预热目录复制或 reflink 出本次运行的私有缓存。jit-rank-*.json 记录预热耗时、缓存文件变更数和字节数。超出预热 shape 的新编译需审阅并扩充项目级 profile；无法重定位的编译产物应在目标目录专门验证。

预热后默认要求三个缓存的文件清单、大小和修改时间稳定。已审核的动态情形允许在同一预热模块定义 `allow_cache_change(backend, relative_path, config)`；只对该项目明确允许的缓存活动返回 True，例如已知计时元数据。未获批准的预热后变化使本次检查或训练退出失败，报告保留变更计数。该检查在程序结束时执行；节点中断时结合日志和初始 running 记录排查。
