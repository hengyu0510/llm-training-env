"""Runtime environment policy, shared by rendering and worker startup."""
import hashlib
import json
import os
import re
from pathlib import Path


def settings(c, gpus=None, runtime=False):
    env = {"NCCL_DEBUG": "WARN"}
    if c.get("debug_nccl"):
        env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET")
    interfaces = c.get("socket_interfaces") or []
    devices = c.get("rdma_devices") or []
    for token in [*interfaces, *devices]:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", token):
            raise ValueError("invalid exact-match network device/interface")
    if interfaces:
        env["NCCL_SOCKET_IFNAME"] = "=" + ",".join(interfaces)
    backend = c.get("network_backend")
    if backend == "tcp":
        if devices or c.get("rdma_ports"):
            raise ValueError("TCP conflicts with explicit RDMA filters")
        env["NCCL_IB_DISABLE"] = "1"
    elif backend in ("ib", "roce") and devices:
        ports = c.get("rdma_ports") or []
        if ports and (len(ports) != len(devices) or any(not isinstance(p, int) or p < 1 for p in ports)):
            raise ValueError("rdma_ports must pair positive port numbers with rdma_devices")
        env["NCCL_IB_HCA"] = "=" + ",".join(f"{d}:{ports[i]}" if ports else d for i, d in enumerate(devices))
    cores = c.get("cpu_cores_per_node")
    gpus = gpus or c.get("gpus_per_node")
    if runtime:
        cores = len(os.sched_getaffinity(0))
    threads = c.get("omp_num_threads") or (max(1, cores // gpus) if cores and gpus else None)
    if threads:
        env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    for field, key in (("uv_cache_dir", "UV_CACHE_DIR"), ("hf_cache_dir", "HF_HOME")):
        if c.get(field):
            env[key] = c[field]
    abi = [c.get(f) for f in ("training_image_digest","gpu_architecture","driver_version","framework_version")]
    suffix = hashlib.sha256(json.dumps(abi).encode()).hexdigest()[:24]
    for field, key in (("torch_extensions_dir","TORCH_EXTENSIONS_DIR"),("triton_cache_dir","TRITON_CACHE_DIR"),
                       ("jit_cache_dir","TORCHINDUCTOR_CACHE_DIR")):
        if c.get(field):
            env[key] = str(Path(c[field]) / suffix)
    return env


def check_nccl_vars(version, cfg, variables):
    """Use the worker's actual linked NCCL version before a process group starts."""
    actual = tuple(version)
    if cfg.get("nccl_version") and ".".join(map(str,actual)) != cfg["nccl_version"]:
        raise ValueError("loaded NCCL version differs from reviewed configuration")
    if any(variables.get(k,"").startswith("=") for k in ("NCCL_IB_HCA","NCCL_SOCKET_IFNAME")) and actual < (2,20,3):
        # Earlier releases may support exact matching. Verify the site's archived manual
        # before using these filters with the conservative adapter.
        review=json.loads(Path(cfg["compatibility_review"]).read_text())
        if review.get("nccl_exact_match_version")!=".".join(map(str,actual)):
            raise ValueError("review exact device filter support for the installed NCCL release")
    for name, introduced in (("NCCL_DEBUG_FILE",(2,2,12)),("NCCL_DEBUG_SUBSYS",(2,3,4))):
        if name in variables and actual < introduced:
            raise ValueError(f"{name} unsupported by loaded NCCL {actual}")
