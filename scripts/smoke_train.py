#!/usr/bin/env python3
"""One GPU worker. Invoke through launch.py inside the allocated training image."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid


def write(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    os.replace(f.name, path)


def hook(cfg, file, context):
    root = Path(cfg["project_root"]).resolve()
    path = (root / file).resolve(strict=True)
    if not path.is_relative_to(root) or path.suffix != ".py":
        raise ValueError("probe must be a reviewed project-local Python file")
    spec = importlib.util.spec_from_file_location("project_validation_probe", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root))
    try:
        spec.loader.exec_module(module)
        result = module.validate(context)
        if result is not True:
            raise RuntimeError("project probe must return True after checking its results")
    finally:
        sys.path.pop(0)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime(torch, cfg):
    import ctypes
    from fingerprint import ENV_KEYS, protected, runtime as base_runtime
    data=base_runtime()
    # Query the exact shared runtime already mapped by this worker.
    libs={line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
          if "/libcudart.so" in line and line.split()[-1].startswith("/")}
    if len(libs)!=1:
        raise RuntimeError("cannot uniquely identify loaded CUDA runtime")
    version=ctypes.c_int()
    if ctypes.CDLL(libs.pop()).cudaRuntimeGetVersion(ctypes.byref(version))!=0:
        raise RuntimeError("CUDA runtime version query failed")
    data["cuda_runtime_version"]=f"{version.value//1000}.{(version.value%1000)//10}"
    package={"native":"torch","fsdp":"torch","fsdp2":"torch","megatron":"megatron-core",
             "deepspeed":"deepspeed"}[cfg["parallel_framework"]]
    actual=md.version(package)
    if cfg["framework_version"]!=actual:
        raise ValueError(f"{package} installed version differs from target framework_version")
    if str(cfg["container_cuda_version"])!=data["cuda_runtime_version"]:
        raise ValueError("loaded CUDA runtime differs from target")
    if not (data["python_version"]==cfg["python_version"] or data["python_version"].startswith(cfg["python_version"]+".")):
        raise ValueError("active Python differs from target")
    if cfg.get("nccl_version") and cfg["nccl_version"]!=data["nccl_version"]:
        raise ValueError("loaded NCCL differs from target")
    major, minor = torch.cuda.get_device_capability()
    if str(cfg.get("gpu_architecture")) != f"{major}.{minor}":
        raise ValueError("allocated GPU compute capability differs from target")
    drivers = subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                      text=True,timeout=10).splitlines()
    if {v.strip() for v in drivers} != {cfg["driver_version"]}:
        raise ValueError("actual worker driver differs from validated driver")
    data.update(driver_version=cfg["driver_version"],framework_version=actual,architecture=[major,minor],
                protected_deps=protected(cfg["protected_deps"]),
                relevant_env_vars={k:os.environ[k] for k in ENV_KEYS if k in os.environ})
    return data


def cuda(torch, cfg, context):
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[cfg.get("precision") or "fp32"]
    x = torch.ones(16, 16, device="cuda", dtype=dtype)
    if not (x @ x == 16).all().item():
        raise RuntimeError("CUDA matrix product mismatch")
    evidence = Path("/opt/llm/evidence")
    verifier = "/opt/llm/tool/check_dependencies.py"
    if context["local_rank"]==0:
        subprocess.run([sys.executable, verifier, "verify"], check=True, timeout=cfg["test_timeout_seconds"])
    torch.distributed.barrier()
    for target, artifact in [("uv_lock_path", "uv.lock"), ("heavy_deps_lock_path", "heavy-deps.lock")]:
        if (evidence / artifact).read_bytes() != Path(cfg[target]).read_bytes():
            raise ValueError(f"{artifact} differs between the target and image")
    from check_dependencies import kernel
    hooks = cfg.get("kernel_probes") or {}
    builtin_ops=[]
    for entry in json.loads((evidence / "heavy-deps.lock").read_text())["packages"]:
        if entry["package_name"] not in hooks:
            for op in entry["required_ops"]:
                kernel(op)
                builtin_ops.append(op)
    return {"hooks":{name:hook(cfg,path,context) for name,path in hooks.items()},
            "builtins":sorted(builtin_ops),"precision":cfg["precision"],
            "protected_snapshot_sha256":hashlib.sha256((evidence/"protected.json").read_bytes()).hexdigest(),
            "heavy_lock_sha256":hashlib.sha256((evidence/"heavy-deps.lock").read_bytes()).hexdigest(),
            "uv_lock_sha256":hashlib.sha256((evidence/"uv.lock").read_bytes()).hexdigest()}


def collective(torch, dist, rank, world):
    rows = []
    for chunk in [1024, 1 << 20, 4 << 20]:
        for op in ["all_reduce", "all_gather", "reduce_scatter"]:
            # Size describes the per-rank full collective buffer; keep allocation bounded.
            local = max(1, chunk // (4 * world))
            count = local * world
            # Keep reduction values exactly representable even at large world sizes.
            part = torch.full((local,), float(rank + 1), device="cuda")
            full = torch.full((count,), float(1 + rank % 7), device="cuda")
            recv = torch.empty_like(full) if op != "reduce_scatter" else torch.empty_like(part)
            samples = []
            for iteration in range(6):
                if op == "all_reduce":
                    recv.copy_(full)
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                if op == "all_reduce":
                    dist.all_reduce(recv)
                elif op == "all_gather":
                    dist.all_gather_into_tensor(recv, part)
                else:
                    dist.reduce_scatter_tensor(recv, full)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if iteration:
                    samples.append(elapsed)
                expected = (torch.arange(1, world + 1, device="cuda").repeat_interleave(local)
                            if op == "all_gather" else (world//7)*28+(world%7)*(world%7+1)//2)
                if not torch.eq(recv, expected).all().item():
                    raise RuntimeError(f"{op} produced incorrect elements on rank {rank}")
            median = statistics.median(samples)
            alg = count * 4 / median / 1e9
            rows.append(dict(op=op, bytes=count * 4, latency_us=median * 1e6,
                             alg_GBps=alg, bus_GBps=alg * (world-1) / world * (2 if op == "all_reduce" else 1)))
    return rows


def leader_nonce(path, key, node_index, node_count, write_phase):
    """Constant metadata operations per node. Read the previous physical node's file."""
    if write_phase:
        with (path/f"ack-{node_index}").open("x") as stream:
            stream.write(f"{key}/{node_index}")
    else:
        previous=(node_index-1)%node_count
        if (path/f"ack-{previous}").read_text()!=f"{key}/{previous}":
            raise ValueError("missing or incorrect cross-node storage nonce")


def scratch_dir(dist, cfg):
    import torch
    token = torch.zeros(16, dtype=torch.uint8, device="cuda")
    if dist.get_rank() == 0:
        token.copy_(torch.tensor(list(uuid.uuid4().bytes), dtype=torch.uint8))
    dist.broadcast(token, 0)
    key = bytes(token.tolist()).hex()
    path = Path(cfg["checkpoint_path"]) / ("llm-env-smoke-" + key)
    local=int(os.environ["LOCAL_RANK"])
    local_size=int(os.environ["LOCAL_WORLD_SIZE"])
    nodes=dist.get_world_size()//local_size
    node_index=dist.get_rank()//local_size
    def phase(action):
        error=None
        try:
            action()
        except (OSError,ValueError) as exc:
            error=exc
        ok=torch.tensor(int(error is None),device="cuda",dtype=torch.int)
        dist.all_reduce(ok,op=dist.ReduceOp.MIN)
        if ok.item()!=1:
            raise RuntimeError("shared filesystem check failed on at least one node") from error
    phase(lambda:path.mkdir(mode=0o700) if dist.get_rank()==0 else None)
    for write_phase in (True,False):
        phase(lambda:leader_nonce(path,key,node_index,nodes,write_phase) if local==0 else None)
    return path


def ddp_train(torch, dist, cfg, path):
    from torch.nn.parallel import DistributedDataParallel
    rank = dist.get_rank()
    local = torch.cuda.current_device()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.get("precision"))
    torch.manual_seed(cfg["seed"] if cfg.get("seed") is not None else 937)
    def fresh():
        model = DistributedDataParallel(torch.nn.Linear(8, 4).cuda(), device_ids=[local])
        return model, torch.optim.AdamW(model.parameters(), lr=0.001)
    def step(model, opt):
        opt.zero_grad()
        for i in range(2):
            with torch.autocast("cuda", enabled=dtype is not None, dtype=dtype):
                x = torch.ones(3, 8, device="cuda") * (1 + i + rank % 7) / 8
                loss = model(x).float().square().mean() / 2
            if not torch.isfinite(loss).item():
                raise RuntimeError("nonfinite loss")
            loss.backward()
        for p in model.parameters():
            if not torch.isfinite(p.grad).all().item():
                raise RuntimeError("nonfinite gradient")
            reference = p.grad.clone()
            dist.broadcast(reference, src=0)
            torch.testing.assert_close(reference, p.grad)
        opt.step()
    model, opt = fresh()
    step(model, opt)
    if rank == 0:
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), step=1), path/"ddp.pt")
    dist.barrier()
    # Compare a resumed optimizer step to the uninterrupted continuation.
    step(model, opt)
    resumed, optimizer = fresh()
    state = torch.load(path/"ddp.pt", map_location=f"cuda:{local}", weights_only=True)
    resumed.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if state["step"] != 1:
        raise RuntimeError("wrong checkpoint step")
    step(resumed, optimizer)
    for a, b in zip(model.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b)


def builtin_framework(torch, dist, cfg, path, ctx):
    name = cfg["parallel_framework"].lower()
    if name in {"native", "ddp", "pytorch"}:
        return "ddp"
    if name in {"fsdp", "fsdp2", "deepspeed", "megatron", "megatron-core"}:
        from framework_probe import validate
        validate(name, torch, dist, cfg, path)
        return name
    if not cfg.get("framework_probe"):
        raise ValueError("missing project-specific framework_probe")
    return "custom"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--probe", choices=["cuda", "collective", "smoke"], required=True)
    p.add_argument("--expected-nodes", type=int, required=True)
    p.add_argument("--expected-gpus", type=int, required=True)
    p.add_argument("--target", action="store_true")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())["config"]
    rank, local, world = (int(os.environ[k]) for k in ("RANK","LOCAL_RANK","WORLD_SIZE"))
    if world != a.expected_nodes * a.expected_gpus:
        raise ValueError("unexpected world size")
    import torch
    import torch.distributed as dist
    # Some Slurm layouts expose a single visible device per task.
    index = 0 if torch.cuda.device_count() == 1 else local
    if (a.probe=="collective" and a.expected_nodes==1 and cfg.get("nccl_tests_dir")
            and rank==0 and torch.cuda.device_count()>=a.expected_gpus):
        from nccl_bench import run_bench
        rows=run_bench(cfg["nccl_tests_dir"],[socket.gethostname()],a.expected_gpus,
                       a.report_dir,cfg["test_timeout_seconds"])
        write(a.report_dir/"nccl-tests.json", {"checks":rows})
        if any(r["status"]!="PASS" for r in rows):
            raise RuntimeError("official nccl-tests execution failed")
    torch.cuda.set_device(index)
    dist.init_process_group("nccl", timeout=dt.timedelta(seconds=cfg["collective_timeout_seconds"]))
    try:
        hostname = os.getenv("LLM_ENV_NODE_NAME") or os.getenv("LLM_PHYSICAL_NODE") or socket.gethostname()
        device = torch.cuda.get_device_properties(index)
        if not getattr(device, "uuid", None):
            raise ValueError("target PyTorch must expose the CUDA device UUID for mapping evidence")
        ctx = dict(config=cfg, rank=rank, local_rank=local, world_size=world, device=index)
        rec = dict(probe=a.probe, rank=rank, local_rank=local, world_size=world, hostname=hostname,
                   gpu_uuid=str(device.uuid), log_hostname=socket.gethostname(), runtime=runtime(torch, cfg), pid=os.getpid(),
                   p2p=[torch.cuda.can_device_access_peer(index,j) for j in range(torch.cuda.device_count()) if j != index])
        if a.probe == "cuda" or a.target:
            rec["kernel_probes"] = cuda(torch, cfg, ctx)
        if a.probe == "collective":
            rec["metrics"] = collective(torch, dist, rank, world)
            if a.expected_nodes > 1:
                rec["shared_storage"] = str(scratch_dir(dist, cfg))
        elif a.probe=="smoke":
            path = scratch_dir(dist, cfg)
            ctx["checkpoint_dir"] = str(path)
            ddp_train(torch, dist, cfg, path)
            rec["framework"] = builtin_framework(torch, dist, cfg, path, ctx)
            if cfg.get("framework_probe"):
                rec["framework_probe"] = hook(cfg, cfg["framework_probe"], ctx)
            if a.target:
                if not cfg.get("target_probe"):
                    raise ValueError("L5 requires a reviewed target_probe using project training configuration")
                rec["target_probe"] = hook(cfg, cfg["target_probe"], ctx)
            rec["precision"]=cfg["precision"]
            rec["optimizer_config_hash"]=hashlib.sha256(json.dumps(cfg.get("optimizer_config") or {},sort_keys=True).encode()).hexdigest()
            rec["resumed"] = True
            rec["checkpoint_dir"] = str(path)
        torch.cuda.synchronize()
        dist.barrier()
        write(a.report_dir / f"rank-{rank}.json", rec)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
