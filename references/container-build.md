# 固化镜像与离线交付

核验日期 2026-12-06。此实现使用 Docker Buildx 单目标平台、BuildKit bind/cache mounts 和 OCI archive exporter。交付机器可识别 buildx v0.39.1；部署前核对目标 builder 支持 OCI exporter，内置 docker driver 可能需要 containerd image store，或已有 docker-container builder。不要擅自创建远程 builder。[Buildx build](https://docs.docker.com/reference/cli/docker/buildx/build/)

## 输入与身份

1. 从目标月版 NGC release notes 和节点报告确定基础镜像标签、目标平台。授权联网后执行 `docker buildx imagetools inspect "$BASE_TAG"`，保存 manifest/index digest、media type、平台和核验记录。通过镜像镜像站时对其实际内容重新核验。把 tag 与 digest 分别写入目标字段。digest 校验内容完整性，发布者身份应通过团队信任的仓库、签名和发布流程校验。[Buildx imagetools inspect](https://docs.docker.com/reference/cli/docker/buildx/imagetools/inspect/)
2. OCI index 可以引用多个平台 manifest；平台 manifest 包含 config 和 layers。Docker image ID 通常是 config digest。比较两个标识前先记录 media type 和平台。最终训练引用 `training_image@training_image_digest`。可将多平台 index 或明确的单平台 manifest 作为最终锚点，所有运行时必须支持同一锚点。Apptainer SIF 等转换产物另行固定其 SHA256 和源 OCI 身份。
3. 为目标基础镜像预制匹配的依赖清单和 wheelhouse，详见 references/dependency-management.md。将目标平台 uv wheel 的已核验 SHA256 写入 `uv_wheel_sha256`。目标 uv release 必须支持 lock/export/hashed install 参数。正式构建接受固定 `package=version` 的系统依赖并在 base 内用 dpkg-query 核对。若依赖缺失，在另行授权的派生基础镜像中从 apt snapshot 安装精确版本，然后为派生 base 重新获取 digest。非 Debian 基础镜像应自备软件包清单并采用其原生验证。生成的镜像保存 dpkg 清单，使用可变 apt 镜像源的上游构建仅能以留存 OCI 内容复用。

## 构建与验收

以下命令在 Skill 根目录运行，`R` 指向同次 generate 的 resolved_config.json，`OUT` 是专用报告目录。先在计划中核对目标、缓存、输出位置、网络和 CPU/磁盘成本。stage 会创建全新的构建目录，逐项复制匹配 lock 的 wheel 和已批准的输入；.dockerignore 默认排除全部内容。不要将含认证信息的 URL 写入 pyproject、lock 或 build_args，registry 认证由既有凭据代理提供。公开配置只写源标识。默认策略拒绝额外 Docker build args。

```bash
scripts/build_image.sh --config "$R" --report-dir "$OUT" --dry-run
# 在用户授权 CPU/磁盘与拉取 base 后运行；cluster.yaml 同时启用相应许可
scripts/build_image.sh --config "$R" --report-dir "$OUT" --authorize-build --authorize-network
```

`RUN --network=none` 约束构建层。基础镜像及 Dockerfile frontend 的获取由 builder 控制；完全离线部署时运维人员需先将镜像及 builder 内容库预置完成，并在外部隔离其出网。此时使用 `--offline-builder` 代替联网授权。默认依赖 BuildKit layer cache、带互斥的 uv cache mount，生成一次后分发 OCI archive。独立 builder 之间可由管理员导入、导出 BuildKit cache，无需将训练源码纳入构建上下文。

构建后保存的 build-*/image.json 记录训练镜像的真实 descriptor digest、目标平台 manifest 与 config ID。只有在本地 OCI 描述符和 blobs 通过哈希复核后才产生成功记录。把该结果审阅后写回 cluster.yaml，重新 resolve。已有固定最终 digest 的目标必须匹配实际导出内容。若需要直接发布，另行授权 `--authorize-push`、`allow_image_push` 和网络操作；使用 skopeo copy --all --preserve-digests 拷贝已核验归档，目标不支持保留 digest 时中止。也可在授权的离线分发流程中使用历史归档。

```bash
scripts/check_image.sh --config "$R" --archive "$OCI_ARCHIVE" --report-dir "$OUT"
```

生成计划成功仅说明可构建；构建完成只证明镜像完整性。随后以相同不可变标识运行 L1–L5。系统包、镜像配置时间、构建工具、输入 wheel、BuildKit 版本及生成器差异都可能改变最终字节。回滚时切换已验收的历史 digest、锁和配置快照，保留失败构建目录用于调查。

基础镜像验证在写入构建上下文前执行。联网 builder 对固定引用执行 imagetools inspect 的 raw descriptor 检查，再读取目标平台 manifest 的 config。离线 builder 默认检查本地 Docker image store 的 RepoDigests、OS、architecture；仅在 BuildKit 内预置的场景可提供 `build_image.sh --base-archive "$BASE_OCI" --offline-builder` 作为独立内容证据。构建目录保留 base-identity.json。若配置 build_cache_dir，cache 以单次构建名分目录导出，下次仅导入有完整 index.json 的最近 cache；保留仍在使用的 cache 目录。构建时填写真实 base、目标平台、wheelhouse、锁和评审，不必提前填写最终 image digest、SIF hash、作业队列或尚未分配的训练节点。
