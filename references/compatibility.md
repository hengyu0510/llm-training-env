# GPU 与驱动兼容性评审

核验日期 2026-12-06。部署时记录具体 NGC 发布版及 release notes URL、目标平台和 manifest digest、GPU SKU/compute capability、驱动分支、OS、host toolkit、容器 runtime、torch 编译 CUDA、NCCL、Python ABI、nvcc/编译器和扩展版本。保留对照记录和审批时间，提交 compatibility_review。须按所选发布版核验；模板无法预判任意版本组合。

1. `nvidia-smi` 的 CUDA Version 表示驱动报告的支持级别。host nvcc 来自宿主机 toolkit；容器内应分别测量 runtime 与 `torch.version.cuda`。容器使用宿主驱动。将驱动分支与 NVIDIA 对此 CUDA 系列的最低要求、GPU 适用范围和已知限制对照。若依赖 forward compatibility 包，核对该平台的明确支持和实际加载库。驱动版本与 toolkit 版本属于不同编号体系。[NVIDIA CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)
2. 选定 NGC 标签对应月版 release notes，核对 Driver Requirements、GPU 范围、CUDA、PyTorch 和已知问题。记录具体 release URL 以及异常条件。无需为每个训练节点安装 host CUDA 编译器；仅在 host 构建模式实际需要时检查它。无法核验组合时保留 NOT_RUN，阻止训练就绪。[NGC PyTorch Release Notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/)
3. 对 A100、H100/H800、H200、B200/GB200 以及其他 NVIDIA GPU，读取实际 compute capability、设备数量、MIG 分配、平台（包括 arm64）及可用显存。将每个 wheel 的实际编译目标与设备对应；`TORCH_CUDA_ARCH_LIST` 和架构特定 kernel 参数取决于编译器和项目版本。对 FP16、BF16、FP8 等分别以实际训练配置执行，边界 shape 与 backward 同测；需额外硬件支持时保守阻断。[PyTorch extension 编译](https://docs.pytorch.org/docs/stable/cpp_extension.html)
4. L1 通过目标训练镜像在真实分配的 GPU 上检查 CUDA 初始化、算数、编译扩展及 ABI，随后执行对应框架和算子的 L2–L5。不同节点的驱动、NIC 或架构变化应记录并重验。若失败发生于 CUDA module load，保存动态库路径、异常和架构证据后重新选择受支持的软件组合。

compatibility_review 使用 JSON 对象，gpu_architecture、driver_version、container_cuda_version、base_image_digest 分别复制已核验的目标值。supported 是实际查阅后的布尔结论，reviewed_at 是 ISO 日期或时间戳，sources 是对应版本的官方 HTTPS 页面数组。实际建镜像前会检查内容与配置相符。主机的兼容性评审和实际 CUDA 初始化分别提供文档和运行证据。评审记录变更应触发后续复核。
